#![expect(
    unsafe_code,
    reason = "a global allocator that counts the bytes allocated"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::Arc,
};

use symphony::{formats::Table, Declared, Engine, Event, Events, Input, Parser};

struct Counting;

thread_local! {
    /// A constant without a destructor, so the allocator reaches the count without one.
    static ALLOCATED: Cell<usize> = const { Cell::new(0) };
}

fn count(bytes: usize) {
    ALLOCATED.with(|count| count.set(count.get() + bytes));
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: the layout is the caller's, handed to the system allocator unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: `ptr` came from `alloc` or `realloc` above with this layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const TABLES: [(&str, &str); 2] = [
    ("gemma4", "<|tool_call>"),
    ("function_gemma", "<start_function_call>"),
];

const HOLDS: [(&str, &str, &str); 7] = [
    ("call:", "a", "{"),
    ("call:f{", "a", ":1}"),
    ("call:f{k:", "1", "}"),
    ("call:f{", " ", "}"),
    ("call:f{k:", " ", "1}"),
    ("call:f{k:[]", " ", "}"),
    ("call:f{}x", " ", "x"),
];

const TAGGED: [(&str, &str, &str); 7] = [
    (
        "minimax_m2",
        "<minimax:tool_call>\n<invoke name=\"",
        "f\">\n<parameter name=\"",
    ),
    (
        "steptml",
        "<｜tool_calls_begin｜><｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name=\"",
        "f\"><steptml:parameter name=\"",
    ),
    (
        "dots3",
        "<dots_function_call>\n<invoke name=\"",
        "f\">\n<parameter name=\"",
    ),
    ("minicpm5", "<function name=\"", "f\"><param name=\""),
    (
        "deepseek_v4.1",
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"",
        "f\">\n<｜DSML｜ parameter name=\"",
    ),
    (
        "deepseek_v4",
        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"",
        "f\">\n<｜DSML｜parameter name=\"",
    ),
    (
        "deepseek_v3.2",
        "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"",
        "f\">\n<｜DSML｜parameter name=\"",
    ),
];

const PIECE: usize = 16;

const PIECES: usize = 2048;

const BOUND: usize = 8;

fn engine<'d>(table: Table, start: &'d str, out: &mut Events<'d>) -> Engine {
    let mut engine = Engine::new(table.format(), Declared::shared(Arc::from([])));
    for input in [
        Input::Prompt {
            token_ids: &[],
            text: "",
        },
        Input::Delta {
            token_ids: &[],
            text: start,
            spans: &[],
        },
    ] {
        let fed = engine.feed(input, out);
        assert!(fed.is_ok(), "the start is taken: {fed:?}");
    }
    engine
}

fn allocated<'d>(engine: &mut Engine, deltas: &[&'d str], out: &mut Events<'d>) -> usize {
    let before = ALLOCATED.with(Cell::get);
    for text in deltas {
        let fed = engine.feed(
            Input::Delta {
                token_ids: &[],
                text,
                spans: &[],
            },
            out,
        );
        assert!(fed.is_ok(), "the delta is taken: {fed:?}");
    }
    ALLOCATED.with(Cell::get) - before
}

#[test]
fn a_hold_that_lasts_many_deltas_allocates_in_proportion_to_the_bytes_fed() {
    for (table, opener) in TABLES {
        for (call, unit, end) in HOLDS {
            let start = format!("{opener}{call}");
            let piece = unit.repeat(PIECE);
            let mut out = Events::new();
            let named = Table::named(table).expect("a table of the syntax");
            let mut engine = engine(named, &start, &mut out);
            let events = out.len();
            let bytes = allocated(&mut engine, &vec![piece.as_str(); PIECES], &mut out);
            assert_eq!(
                out.len(),
                events,
                "{table}, {call:?} and {unit:?}: the bytes are held"
            );
            assert!(
                bytes <= BOUND * PIECE * PIECES,
                "{table}, {call:?} and {unit:?}: {PIECES} deltas of {PIECE} bytes allocated \
                 {bytes} bytes: a held byte is not copied again at every delta"
            );
            allocated(&mut engine, &[end], &mut out);
            assert!(
                out.len() > events,
                "{table}, {call:?} and {unit:?}: {end:?} ends the hold"
            );
        }
    }
}

#[test]
fn a_delta_that_repeats_the_opening_marker_allocates_in_proportion_to_its_bytes() {
    for (table, opener) in TABLES {
        let text = opener.repeat(PIECES);
        let mut out = Events::new();
        let named = Table::named(table).expect("a table of the syntax");
        let mut engine = engine(named, opener, &mut out);
        let bytes = allocated(&mut engine, &[text.as_str()], &mut out);
        assert!(
            bytes <= BOUND * text.len(),
            "{table}: a delta of {} bytes allocated {bytes} bytes",
            text.len()
        );
        assert!(
            !out.iter()
                .any(|event| matches!(event, Event::ToolCallStart { .. })),
            "{table}: no call starts before its header's brace: {:?}",
            out.as_slice()
        );
    }
}

#[test]
fn a_tag_tail_that_lasts_many_deltas_allocates_in_proportion_to_the_bytes_fed() {
    let name = "n".repeat(PIECE * PIECES);
    let piece = "a".repeat(PIECE);
    for (table, call, parameter) in TAGGED {
        for start in [
            format!("{call}{name}\""),
            format!("{call}{parameter}{name}\""),
        ] {
            let tag = &start[..start.len() - name.len() - 1];
            let mut out = Events::new();
            let named = Table::named(table).expect("a table whose tags end at an angle");
            let mut engine = engine(named, &start, &mut out);
            let events = out.len();
            let bytes = allocated(&mut engine, &vec![piece.as_str(); PIECES], &mut out);
            assert_eq!(out.len(), events, "{table}, {tag:?}: the tail is held");
            assert!(
                bytes <= BOUND * PIECE * PIECES,
                "{table}, {tag:?}: {PIECES} deltas of {PIECE} bytes allocated {bytes} bytes: \
                 the name is not copied again at every delta of its tail"
            );
            allocated(&mut engine, &[">"], &mut out);
            assert!(
                out.len() > events,
                "{table}, {tag:?}: the angle ends the tail"
            );
        }
    }
}
