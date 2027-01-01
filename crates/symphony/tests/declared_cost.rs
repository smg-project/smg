//! Pins allocation counts of declared tools and streamed deltas; a separate executable so it can
//! declare the counting allocator.

#![expect(unsafe_code, reason = "a global allocator that counts allocations")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    borrow::Cow,
    cell::Cell,
    collections::BTreeSet,
    hint::black_box,
    sync::Arc,
};

use openai_protocol::common::{Function, Tool};
use serde_json::{json, Map, Value};
use symphony::{
    formats::Table,
    grammar::{Output, OutputChoice, OutputPosition},
    shape::{
        intern, Arguments, Atom, CallShape, Class, End, NameSource, Pattern, Slot, ValueParser,
    },
    CallSyntax, Declared, Emits, Engine, EngineFinish, Event, Events, Format, Input, Parser,
};

struct Counting;

thread_local! {
    /// A constant without a destructor, so the allocator reaches the count without one.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static ALLOCATED: Cell<usize> = const { Cell::new(0) };
}

fn count_one(size: usize) {
    ALLOCATIONS.with(|count| count.set(count.get() + 1));
    ALLOCATED.with(|bytes| bytes.set(bytes.get() + size));
}

fn allocations() -> usize {
    ALLOCATIONS.with(Cell::get)
}

fn allocated() -> usize {
    ALLOCATED.with(Cell::get)
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_one(layout.size());
        // SAFETY: the layout is the caller's, handed to the system allocator unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_one(new_size);
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during(work: impl FnOnce()) -> usize {
    let before = allocations();
    work();
    allocations() - before
}

fn tools() -> Arc<[Tool]> {
    let filler =
        "a description long enough to make the schema weigh what a real one does ".repeat(24);
    (0..10)
        .map(|k| Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: format!("lookup_{k}"),
                description: Some(filler.clone()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "the record key"},
                        "fields": {"type": "array", "items": {"type": "string"}},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                        "filter": {
                            "type": "object",
                            "properties": {
                                "since": {"type": "string", "format": "date-time"},
                                "status": {"type": "string", "enum": ["open", "closed", "any"]}
                            }
                        }
                    },
                    "required": ["key"]
                })),
                strict: None,
                extra: Default::default(),
            },
        })
        .collect()
}

#[test]
fn holding_what_a_request_declares_allocates_nothing() {
    let tools = tools();
    assert!(
        tools
            .iter()
            .all(|tool| serde_json::to_string(tool).map_or(0, |json| json.len()) > 2_000),
        "the schemas are meant to be large"
    );

    let before = allocations();
    let declared = black_box(Declared::shared(Arc::clone(&tools)));
    let building = allocations() - before;
    assert_eq!(building, 0, "building Declared allocated {building} times");

    let names: Vec<String> = (0..10).map(|k| format!("lookup_{k}")).collect();
    let mut found = 0;
    let reading = allocations_during(|| {
        for name in &names {
            if let Some(schemas) = declared.parameter(name, "limit") {
                black_box(schemas);
                found += 1;
            }
        }
    });
    assert_eq!(found, 10, "every function declares the parameter");
    assert_eq!(
        reading, 0,
        "reading ten parameters' schemas allocated {reading} times"
    );
    assert_eq!(
        Arc::strong_count(&tools),
        2,
        "the tools are shared, not copied"
    );
}

fn allocations_for_delta(engine: &mut Engine, spare: &mut Events<'static>, text: &str) -> usize {
    let mut fed = Ok(());
    let mut out = std::mem::take(spare);
    let allocations = allocations_during(|| {
        fed = engine.feed(
            Input::Delta {
                token_ids: &[],
                text,
                spans: &[],
            },
            &mut out,
        );
        black_box(out.as_slice());
    });
    *spare = out.recycle();
    assert!(fed.is_ok(), "the delta is taken: {fed:?}");
    allocations
}

#[test]
fn a_delta_read_as_text_allocates_nothing_and_one_after_a_held_byte_one_copy() {
    let mut engine = Engine::new(Table::Qwen3.format(), Declared::of(&[]));
    let mut out = Events::new();
    engine
        .feed(
            Input::Prompt {
                token_ids: &[],
                text: "<|im_start|>assistant\n",
            },
            &mut out,
        )
        .expect("prompt");
    black_box(out.drain());
    for text in ["The answer: ", "a<", "b. ", "c<", "d. "] {
        allocations_for_delta(&mut engine, &mut out, text);
    }
    let whole = allocations_for_delta(&mut engine, &mut out, "Steady text. ");
    let holding = allocations_for_delta(&mut engine, &mut out, "e<");
    let after_a_hold = allocations_for_delta(&mut engine, &mut out, "f. ");
    assert_eq!(
        whole, 0,
        "a delta read as text whole allocated {whole} times: its event borrows it and the buffer \
         is the stream's"
    );
    assert_eq!(
        (holding, after_a_hold),
        (whole, whole + 1),
        "a delta that ends in a held byte took {holding} allocations and the one after it \
         {after_a_hold}, where a delta read as text whole takes {whole}; the one after a hold \
         pays one copy, the held bytes joined to it, which no event can borrow"
    );
    engine
        .feed(
            Input::End {
                finish: EngineFinish::Stop,
            },
            &mut out,
        )
        .expect("end");
    black_box(out.drain());
}

#[test]
fn a_delta_of_a_calls_arguments_read_whole_allocates_nothing() {
    let mut engine = Engine::new(Table::Qwen3.format(), Declared::shared(tools()));
    let mut out = Events::new();
    engine
        .feed(
            Input::Prompt {
                token_ids: &[],
                text: "<|im_start|>assistant\n",
            },
            &mut out,
        )
        .expect("prompt");
    black_box(out.drain());
    for text in [
        "Let me look that up.\n",
        "<tool_call>\n",
        "{\"name\": \"lookup_0\", ",
        "\"arguments\": {\"key\": ",
        "\"k7-1\", \"fields\": [\"a\", \"b\", \"c\"], ",
        "\"limit\": 10, \"note\": \"the ",
    ] {
        allocations_for_delta(&mut engine, &mut out, text);
    }
    // The assembler's own copy of the call's bytes grows by doubling, so a long run sets its length
    // and the short delta after it takes the doubling.
    let long_run = "x".repeat(512);
    allocations_for_delta(&mut engine, &mut out, &long_run);
    allocations_for_delta(&mut engine, &mut out, "record ");
    for text in ["record is ", "open and ", "current, as ", "it always was"] {
        let mut events = std::mem::take(&mut out);
        engine
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text,
                    spans: &[],
                },
                &mut events,
            )
            .expect("the delta is taken");
        assert!(
            matches!(
                events.as_slice(),
                [Event::ToolCallArguments { json: Cow::Borrowed(json), source, .. }]
                    if *json == text && matches!(source.text, Cow::Borrowed(bytes) if bytes == text)
            ),
            "the arguments delta {text:?} gave {:?}: one fragment, borrowed whole",
            events.as_slice()
        );
        out = events.recycle();
        let again = allocations_for_delta(&mut engine, &mut out, text);
        assert_eq!(
            again, 0,
            "the arguments delta {text:?} allocated {again} times: its fragment borrows the delta \
             and the buffer is the stream's"
        );
    }
    for text in ["\", \"filter\": {\"status\": \"open\"}}\n", "</tool_call>"] {
        allocations_for_delta(&mut engine, &mut out, text);
    }
    engine
        .feed(
            Input::End {
                finish: EngineFinish::Stop,
            },
            &mut out,
        )
        .expect("end");
    assert!(
        matches!(
            out.as_slice().last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ),
        "the output ends with its one call counted: {:?}",
        out.as_slice()
    );
}

fn streamed_string_argument(
    table: Table,
    prompt: &str,
    opening: &[&str],
    closing: &[&str],
) -> (BTreeSet<usize>, Option<Event<'static>>) {
    let mut engine = Engine::new(table.format(), Declared::shared(tools()));
    let mut out = Events::new();
    let fed = engine.feed(
        Input::Prompt {
            token_ids: &[],
            text: prompt,
        },
        &mut out,
    );
    assert!(fed.is_ok(), "the prompt is taken: {fed:?}");
    black_box(out.drain());
    let mut out = out.recycle();
    for text in opening {
        allocations_for_delta(&mut engine, &mut out, text);
    }
    // No delta ends in a byte that could begin a tag, or in the newline a template puts before
    // the closing tag, so each streams whole.
    let piece = "abcd";
    let mut costs = Vec::with_capacity(500);
    for _ in 0..500 {
        costs.push(allocations_for_delta(&mut engine, &mut out, piece));
    }
    let steady: BTreeSet<usize> = costs[4..].iter().copied().collect();
    let mut events = std::mem::take(&mut out);
    let fed = engine.feed(
        Input::Delta {
            token_ids: &[],
            text: piece,
            spans: &[],
        },
        &mut events,
    );
    assert!(fed.is_ok(), "the delta is taken: {fed:?}");
    assert!(
        matches!(
            events.as_slice(),
            [Event::ToolCallArguments { json: Cow::Borrowed(json), source, .. }]
                if *json == piece && matches!(source.text, Cow::Borrowed(bytes) if bytes == piece)
        ),
        "{}: the arguments delta {piece:?} gave {:?}: one fragment, its text and its source both \
         slices of the delta",
        table.name(),
        events.as_slice()
    );
    out = events.recycle();
    for text in closing {
        allocations_for_delta(&mut engine, &mut out, text);
    }
    let fed = engine.feed(
        Input::End {
            finish: EngineFinish::Stop,
        },
        &mut out,
    );
    assert!(fed.is_ok(), "the end is taken: {fed:?}");
    let finish = out.as_slice().last().cloned().map(Event::into_owned);
    (steady, finish)
}

fn a_tagged_calls_string_argument_streams_borrowed(
    table: Table,
    prompt: &str,
    opening: &[&str],
    closing: &[&str],
) {
    let (steady, finish) = streamed_string_argument(table, prompt, opening, closing);
    assert_eq!(
        steady,
        BTreeSet::from([0]),
        "{}: the deltas of a tagged call's string argument allocated {steady:?} times: each \
         piece's fragment borrows the delta, its text and its source alike, where it was two \
         strings, the escaped text and the source",
        table.name()
    );
    assert!(
        matches!(finish, Some(Event::Finish { tool_calls: 1, .. })),
        "{}: the output ends with its one call counted: {finish:?}",
        table.name()
    );
}

#[test]
fn a_function_tagged_calls_string_argument_streams_borrowed() {
    a_tagged_calls_string_argument_streams_borrowed(
        Table::Qwen3Tagged,
        "<|im_start|>assistant\n",
        &[
            "Let me look that up.\n",
            "<tool_call>\n",
            "<function=lookup_0>\n",
            "<parameter=key>\n",
            "k7-1",
        ],
        &["\n</parameter>\n", "</function>\n", "</tool_call>"],
    );
}

#[test]
fn an_attributed_calls_string_argument_streams_borrowed() {
    a_tagged_calls_string_argument_streams_borrowed(
        Table::KimiK3,
        "<|open|>message role=\"assistant\"<|sep|>",
        &[
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"lookup_0\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"key\" type=\"string\"<|sep|>",
            "k7-1",
        ],
        &[
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
            "<|close|>message<|sep|>",
        ],
    );
}

#[test]
fn a_keyed_calls_string_argument_streams_borrowed() {
    a_tagged_calls_string_argument_streams_borrowed(
        Table::Glm4,
        "<|assistant|>",
        &[
            "\n<tool_call>lookup_0\n",
            "<arg_key>key</arg_key>\n",
            "<arg_value>",
            "k7-1",
        ],
        &["</arg_value>\n", "</tool_call>"],
    );
}

#[test]
fn an_xml_calls_string_argument_streams_borrowed() {
    a_tagged_calls_string_argument_streams_borrowed(
        Table::MinimaxM3,
        "]~b]ai\n",
        &[
            "<tool_call>\n",
            "<invoke name=\"lookup_0\">",
            "<key>",
            "k7-1",
        ],
        &["</key>", "</invoke>\n", "</tool_call>"],
    );
}

#[test]
fn a_run_of_call_objects_in_one_delta_allocates_in_step_with_its_length() {
    let allocated_for = |calls: usize| {
        let call = r#"{"name": "lookup_0", "arguments": {"key": "k7-1", "limit": 10}}"#;
        let text = vec![call; calls].join("; ");
        let mut engine = Engine::new(
            Table::named("json").expect("the table").format(),
            Declared::shared(tools()),
        );
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: "",
                },
                &mut out,
            )
            .expect("prompt");
        black_box(out.drain());
        let before = allocated();
        engine
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text: &text,
                    spans: &[],
                },
                &mut out,
            )
            .expect("delta");
        let bytes = allocated() - before;
        let ends = out
            .as_slice()
            .iter()
            .filter(|event| matches!(event, Event::ToolCallEnd { .. }))
            .count();
        assert_eq!(ends, calls, "every object of the run is a call");
        bytes
    };
    let (run, longer) = (allocated_for(256), allocated_for(1024));
    assert!(
        longer <= 5 * run,
        "four times the calls allocated {longer} bytes where the run allocated {run}"
    );
}

const PIN_CUT_TEXT_CALLS: usize = 1;

#[test]
fn text_the_scanner_cuts_before_a_marker_keeps_its_borrow_of_the_delta() {
    let mut engine = Engine::new(Table::Qwen3.format(), Declared::of(&[]));
    let mut out = Events::new();
    engine
        .feed(
            Input::Prompt {
                token_ids: &[],
                text: "<|im_start|>assistant\n",
            },
            &mut out,
        )
        .expect("prompt");
    black_box(out.drain());
    allocations_for_delta(&mut engine, &mut out, "The answer: ");
    let mut costs = Vec::with_capacity(4);
    for _ in 0..4 {
        costs.push(allocations_for_delta(
            &mut engine,
            &mut out,
            "more text</think>",
        ));
    }
    let cut = costs[3];
    assert_eq!(
        cut,
        PIN_CUT_TEXT_CALLS,
        "a delta of text cut before a marker the table keeps as text allocated {cut} times \
         (the first ones {:?}): the cut text's event borrows the delta, and the marker's own \
         text, the table's, is copied once; a copy of the cut text takes this to one more",
        &costs[..3]
    );
    engine
        .feed(
            Input::End {
                finish: EngineFinish::Stop,
            },
            &mut out,
        )
        .expect("end");
    black_box(out.drain());
}

const PIN_CALL_BOUNDARY_CALLS: [usize; 5] = [3, 4, 4, 0, 2];

#[test]
fn a_call_boundary_allocates_the_calls_own_and_no_copy_of_the_cut_text() {
    let mut engine = Engine::new(Table::Qwen3.format(), Declared::shared(tools()));
    let mut out = Events::new();
    engine
        .feed(
            Input::Prompt {
                token_ids: &[],
                text: "<|im_start|>assistant\n",
            },
            &mut out,
        )
        .expect("prompt");
    black_box(out.drain());
    let turn = [
        "Let me look that up.<tool_call>",
        "\n{\"name\": \"lookup_0\", ",
        "\"arguments\": {\"key\": \"k7\"",
        "}}\n",
        "</tool_call>",
    ];
    let mut costs = [[0usize; 5]; 3];
    for call in &mut costs {
        for (delta, text) in call.iter_mut().zip(turn) {
            *delta = allocations_for_delta(&mut engine, &mut out, text);
        }
    }
    assert_eq!(
        costs[2], PIN_CALL_BOUNDARY_CALLS,
        "a call's open, three argument deltas and close allocated {:?} times (the two calls \
         before {:?}, {:?}): the text cut before the opener is borrowed, the call's own id and \
         name and the fragments the syntax owns are what remains; a copy of the cut text and a \
         fresh event list for the start's events take the open's count from 3 to 5",
        costs[2], costs[0], costs[1]
    );
    engine
        .feed(
            Input::End {
                finish: EngineFinish::Stop,
            },
            &mut out,
        )
        .expect("end");
    assert!(
        matches!(
            out.as_slice().last(),
            Some(Event::Finish { tool_calls: 3, .. })
        ),
        "the output ends with its three calls counted: {:?}",
        out.as_slice()
    );
}

const LONG_TURN_HALF: usize = 256;

#[test]
fn a_call_whose_header_carries_its_id_costs_the_same_late_in_a_long_turn() {
    let table = Table::named("kimi_k2").expect("the table whose header carries the id");
    let mut engine = Engine::new(table.format(), Declared::shared(tools()));
    let mut out = Events::new();
    engine
        .feed(
            Input::Prompt {
                token_ids: &[],
                text: "",
            },
            &mut out,
        )
        .expect("prompt");
    black_box(out.drain());
    allocations_for_delta(&mut engine, &mut out, "<|tool_calls_section_begin|>");
    let call = |place: usize| {
        format!(
            "<|tool_call_begin|>functions.lookup_0:{place}<|tool_call_argument_begin|>\
             {{\"key\": \"k7\"}}<|tool_call_end|>"
        )
    };
    let mut half = |from: usize| -> usize {
        (from..from + LONG_TURN_HALF)
            .map(|place| allocations_for_delta(&mut engine, &mut out, &call(place)))
            .sum()
    };
    let early = half(0);
    let late = half(LONG_TURN_HALF);
    assert!(
        late <= early + early / 10,
        "the second {LONG_TURN_HALF} calls of a turn allocated {late} times and the first \
         {early}: what a call costs does not grow with the calls before it"
    );
    // The ids are the headers' own, so the set is what settled them: a call the reader gave a
    // minted id would prove nothing about the ids the headers carry.
    let last = call(2 * LONG_TURN_HALF);
    let mut read = Events::new();
    engine
        .feed(
            Input::Delta {
                token_ids: &[],
                text: &last,
                spans: &[],
            },
            &mut read,
        )
        .expect("delta");
    let suffix = format!(":{}", 2 * LONG_TURN_HALF);
    assert!(
        read.iter()
            .any(|event| matches!(event, Event::ToolCallStart { id, .. } if id.ends_with(&suffix))),
        "the call's id is its header's: {:?}",
        read.as_slice()
    );
}

#[test]
fn strict_pattern_check_does_not_clone_the_parameters_schema() {
    let lit = |text: &str| Atom::Lit(text.into());
    let run = |class: Class, min: u16, greedy: bool, slot: Slot| Atom::Run {
        class,
        min,
        max: None,
        greedy,
        capture: Some(slot),
    };
    let shape = CallShape {
        header: Pattern(
            [
                run(
                    Class::new([('\t', '\r'), (' ', ' '), ('<', '<')], true),
                    1,
                    true,
                    Slot::Name,
                ),
                lit("<|via|>tool<|body|>"),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Params {
            tag: Pattern(
                [
                    lit("<arg name=\""),
                    run(Class::new([('"', '"')], true), 1, true, Slot::Key),
                    lit("\">\n"),
                    run(Class::any(), 0, false, Slot::Value),
                ]
                .into(),
            ),
            ends: vec![End {
                consume: Pattern([lit("\n</arg>")].into()),
                ahead: Pattern::default(),
            }]
            .into(),
            values: ValueParser::Text { strip: false },
        },
        trailer: Pattern::default(),
        word: Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false),
        hold_cap: 8192,
    };
    let spelling = Format::new("strict-pin")
        .terminal("<|head|>assistant", "<|head|>assistant")
        .terminal("<|via|>reply<|body|>", "<|via|>reply<|body|>")
        .terminal("<|done|>", "<|done|>")
        .terminal("<|stop|><|head|>assistant", "<|stop|><|head|>assistant")
        .terminal("<eos>", "<eos>")
        .terminal(" to=", " to=")
        .state("outside", Emits::Content)
        .state("content", Emits::Content)
        .state("tool_calls", Emits::Arguments)
        .transition("outside", "<|via|>reply<|body|>", "content")
        .transition("content", "<|done|>", "outside")
        .transition("content", "<eos>", "outside")
        .transition("outside", " to=", "tool_calls")
        .transition("tool_calls", "<|stop|><|head|>assistant", "outside")
        .transition("tool_calls", "<eos>", "outside")
        .calls(CallSyntax::Shaped(intern(shape)))
        .closes_at_stop("tool_calls")
        .framing("outside")
        .turn_anchor("<|head|>assistant")
        .stop_tokens(["<|done|>", "<eos>"])
        .output_spelling()
        .expect("shaped output spelling");
    let measure = |tool: &Tool| -> (usize, Option<String>) {
        let tools = std::slice::from_ref(tool);
        let request = Output {
            position: OutputPosition::Start,
            declared: tools,
            callable: tools,
            choice: OutputChoice::Auto,
            parallel: true,
            answer: None,
        };
        let before = allocations();
        let why = black_box(spelling.unenforced(&request));
        let count = allocations() - before;
        (count, why)
    };

    let strict_tool = |parameters: Value| -> Tool {
        serde_json::from_value(json!({
            "type": "function",
            "function": {
                "name": "f",
                "strict": true,
                "parameters": parameters,
            }
        }))
        .expect("strict tool")
    };

    // Reject path: an uncompiled pattern on the last of `n` properties allocates O(1), not O(n).
    let with_uncompiled_tail = |n: usize| -> Tool {
        let mut props = Map::with_capacity(n + 1);
        for i in 0..n {
            props.insert(
                format!("p{i}"),
                json!({"type": "string", "pattern": "^[a-z]+$", "examples": ["abc", "def"]}),
            );
        }
        props.insert(
            "tail".into(),
            json!({"type": "string", "pattern": r"^(?!x)"}),
        );
        strict_tool(json!({"type": "object", "properties": Value::Object(props)}))
    };
    let (small_reject, why_small) = measure(&with_uncompiled_tail(4));
    let (large_reject, why_large) = measure(&with_uncompiled_tail(128));
    assert!(why_small.is_some() && why_large.is_some());
    assert_eq!(
        large_reject, small_reject,
        "strict reject path must not scale allocations with schema size (4 props: {small_reject}, 128 props: {large_reject})"
    );

    // Hot path (`unenforced == None`): growing `examples` adds zero allocations.
    let valid_with_examples = |n: usize| -> Tool {
        let examples: Vec<Value> = (0..n).map(|i| Value::String(format!("ex-{i}"))).collect();
        strict_tool(json!({
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "pattern": "^[a-z]+$",
                    "examples": examples
                }
            },
            "required": ["city"]
        }))
    };
    let (small_ok, ok_small) = measure(&valid_with_examples(1));
    let (large_ok, ok_large) = measure(&valid_with_examples(256));
    assert_eq!((ok_small, ok_large), (None, None));
    assert_eq!(
        large_ok, small_ok,
        "strict pass path must not clone schema examples (1 example: {small_ok}, 256 examples: {large_ok})"
    );
}

#[test]
fn partial_json_unicode_escapes_do_not_allocate_per_hex_unit() {
    let mut escaped = String::from("\"");
    for _ in 0..32 {
        escaped.push_str(r"\u0041");
    }
    for _ in 0..16 {
        escaped.push_str(r"\uD83D\uDE00");
    }
    escaped.push('"');
    let decoded = format!("{}{}", "A".repeat(32), "😀".repeat(16));
    let plain = format!("\"{decoded}\"");

    let parser = symphony::json::PartialJson::default();
    let mut parsed_escaped = None;
    let escaped_allocs = allocations_during(|| {
        parsed_escaped = Some(
            parser
                .parse(black_box(&escaped), true)
                .expect("valid unicode escapes"),
        );
    });
    let mut parsed_plain = None;
    let plain_allocs = allocations_during(|| {
        parsed_plain = Some(
            parser
                .parse(black_box(&plain), true)
                .expect("plain unicode string"),
        );
    });
    let (value, consumed) = parsed_escaped.expect("parsed escaped");
    assert_eq!(consumed, escaped.len());
    assert_eq!(value, json!(decoded));
    assert_eq!(parsed_plain.expect("parsed plain").0, value);
    assert_eq!(
        escaped_allocs, plain_allocs,
        "64 \\uXXXX units allocated {escaped_allocs} times vs {plain_allocs} for the plain string"
    );
}

#[test]
fn pythonic_dict_calls_do_not_allocate_a_json_dom_per_element() {
    let atoms = ["True", "False", "None"];
    let mut nested_items = String::from("[");
    for i in 0..24 {
        if i > 0 {
            nested_items.push_str(", ");
        }
        nested_items.push('[');
        nested_items.push_str(atoms[i % atoms.len()]);
        nested_items.push(']');
    }
    nested_items.push(']');
    let nested =
        format!("<|tool_calls|>[{{'name': 'f', 'arguments': {{'items': {nested_items}}}}}]");

    let pad = nested_items.len() - "[True]".len();
    let flat_items = format!("[True{}]", " ".repeat(pad));
    let flat = format!("<|tool_calls|>[{{'name': 'f', 'arguments': {{'items': {flat_items}}}}}]");
    assert_eq!(nested.len(), flat.len());

    let run = |input: &str| -> (usize, String) {
        let mut engine = Engine::new(Table::Sarashina.format(), Declared::default());
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: "",
                },
                &mut out,
            )
            .expect("prompt");
        let allocs = allocations_during(|| {
            engine
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text: black_box(input),
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("delta");
            engine
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("end");
        });
        let args_json = out
            .into_owned()
            .drain()
            .into_iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json.into_owned()),
                _ => None,
            })
            .collect();
        (allocs, args_json)
    };

    let (flat_allocs, flat_json) = run(&flat);
    let (nested_allocs, nested_json) = run(&nested);
    assert!(flat_json.contains("\"items\""));
    assert!(nested_json.contains("[null]"));
    assert_eq!(
        nested_allocs, flat_allocs,
        "24 nested JSON arrays allocated {nested_allocs} times vs {flat_allocs} for an equal-length flat call"
    );
}
