//! What a request declares about its calls costs nothing to hold: [`Declared::shared`] over the
//! request's tools allocates nothing, however many tools the request declares and however large
//! their schemas, and a parameter's schema is read in place. And a steady stream costs nothing per
//! delta: a delta read as text whole allocates nothing, its event borrows it and the buffer is the
//! stream's, and the engine's hold-back of a possible marker costs the delta after a held byte one
//! copy, the held bytes joined to it; inside a streamed call, a delta of the call's arguments the
//! JSON syntax passes on whole allocates nothing of its own either, its fragment borrows the delta
//! (the assembler's own copy of the call's bytes still grows by doubling as the value lengthens,
//! the one cost that remains, outside the pin); and a tagged syntax's streamed string argument
//! allocates nothing per delta either, on each of the four tagged assemblers, its fragment
//! borrowing the delta as the JSON syntax's does. And a run of call objects in one delta costs in
//! step with its length: an object copies about twice its own bytes at most, however much of the
//! delta stands behind its close. A separate executable, so it can declare the counting allocator
//! the pins need.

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
use serde_json::json;
use symphony::{formats::Table, Declared, Engine, EngineFinish, Event, Events, Input, Parser};

struct Counting;

thread_local! {
    /// The allocations the thread made: each test counts its own, whichever run beside it. A
    /// constant without a destructor, so the count is reached from the allocator without one.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    /// The bytes those allocations asked for; a block that grows counts its new size.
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

/// Ten function tools whose schemas run to about two kilobytes each.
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
            extra: Default::default(),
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

/// Feeds `text` as one delta into the stream's buffer, reads the events in place and recycles
/// the buffer, as a stream's reader does; the allocations it took.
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
    // The stream's first deltas: the content begins, the event list and the scanner's buffers
    // take their capacity. Each `<` at the end of a delta may begin a marker, so it is held and
    // the next delta is scanned after it.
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
    // The call's opener and name: the start's events own the id, the name and the bytes before
    // the arguments; the event list, the scanner's buffers, the object's outline and the judge's
    // own buffers take their capacity as the first members, the first container and the first
    // number arrive.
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
    // The assembler keeps its own copy of the call's bytes in a buffer that grows by doubling, so
    // a long run of the string value sets that buffer's length and the short delta after it is
    // where the doubling lands: the measured deltas below stay a few hundred bytes within the room
    // that leaves, and the pin reads the fragments' cost, not the buffer's growth (which is what
    // remains of an arguments delta's cost, outside the pin).
    let long_run = "x".repeat(512);
    allocations_for_delta(&mut engine, &mut out, &long_run);
    allocations_for_delta(&mut engine, &mut out, "record ");
    // Deltas inside a string value, each a fragment the JSON syntax passes on as the model wrote
    // it: the fragment is a slice of the delta, as a content delta's event is, json and source
    // alike. Each delta is fed twice: the first feed is where the fragment's borrow is read, the
    // second, of the same bytes, where the count is read.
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

/// Drives one call whose string argument streams in four-byte deltas: `prompt` as the prompt,
/// each of `opening` as a delta (the call's opener, its function and the parameter, whose bytes
/// take the buffers' capacity), then five hundred deltas of `abcd`, then each of `closing`. The
/// distinct allocation counts of the string's deltas past the first four (the warm-up), one more
/// delta's events read for their shape (one fragment, borrowed whole), and the output's finish.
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
    // The prompt's events borrowed the prompt; the deltas below are fed through the buffer as
    // the stream's own, recycled between them.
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

/// A tagged syntax writes the call's JSON itself, and used to write every streamed piece of a
/// string argument as its escaped text and carry it as its own source: two strings per delta.
/// Now a piece of the delta reaches its fragment borrowed, text and source alike, as the JSON
/// syntax's fragments do, and a steady stream of such pieces allocates nothing per delta; the
/// pin holds that at zero for each of the four tagged assemblers, so a copy cannot return
/// unnoticed. The escaped copy a piece with a quote, a backslash or a control character still
/// takes is the fragment's own text; the pieces here have none.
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

/// A run of call objects in one delta costs in step with its length: an object takes the delta a
/// piece at a time, each piece at most as long as the larger of 1,024 bytes and what the object
/// holds, and stops at the piece that holds its close, so four times the calls allocate about
/// four times the bytes. Every object appending the rest of the delta to its own copy allocated
/// sixteen times the bytes.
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

/// What a delta of text cut before a marker the table keeps as text allocates today: the
/// marker's own text, once; the cut text's event borrows the delta.
const PIN_CUT_TEXT_CALLS: usize = 1;

/// A delta the scanner cuts, text before a marker: the text piece is a slice of the delta,
/// and its event borrows it, as a delta read as text whole does; what the delta still pays is
/// the marker's own text where the table keeps the marker as text (the table's bytes, which no
/// event can borrow), one allocation.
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
    // The answer begins; then a thought's closer where no thought is open, which the table
    // leaves as text after the text before it: the scan cuts the delta in two. The first
    // deltas take the buffers' capacity; the pin reads a later one.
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

/// What a call's open (at the end of a text delta), its three argument deltas and its close
/// allocate today, delta by delta: the call's id and its start's events, the fragments the JSON
/// syntax owns as the value grows (the first argument delta takes the room of a usual object, so
/// the next two do not grow the copy), the close's events; the text cut before the opener and
/// the source of the call's end are borrowed.
const PIN_CALL_BOUNDARY_CALLS: [usize; 5] = [3, 4, 4, 0, 2];

/// A call opened at the end of a text delta, fed its arguments in three deltas and closed:
/// what each delta allocates is the call's own (its id, its name, the fragments the syntax
/// owns), never a copy of the text the scan cut before the opener.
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
    // Two calls warm the buffers (the event list, the scanner's, the assembler's); the third
    // call is read.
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

/// The calls in each half of the long turn: enough for a cost that grows with the calls before
/// a call to show, since the second half would then allocate three times what the first does.
const LONG_TURN_HALF: usize = 256;

/// A table whose header carries the call's id settles each id against the ids the output gave
/// already, and a call costs the same wherever it stands in the turn: the engine holds those
/// ids once, as a set. Copied to every call's reader, the list cost each call a copy of every
/// id before it, and a turn of calls the square of their count.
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
