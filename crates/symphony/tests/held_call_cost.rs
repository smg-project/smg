//! A call the model never finishes costs what its bytes cost. The Gemma call syntax holds a
//! header before its brace, a key before its colon, a bare value before its end and the
//! whitespace between them, and a hold that lasts many deltas allocates in proportion to the
//! bytes fed: the reader keeps the buffer it holds them in and adds to it, where a fresh copy
//! of everything held at every delta cost the square of the hold's length. A separate
//! executable, so it can declare the counting allocator the pin needs.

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
    /// The bytes the thread asked of the allocator: each test counts its own, whichever run
    /// beside it. A constant without a destructor, so the count is reached from the allocator
    /// without one.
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

/// The two tables of the syntax, each with the marker that opens its call.
const TABLES: [(&str, &str); 2] = [
    ("gemma4", "<|tool_call>"),
    ("function_gemma", "<start_function_call>"),
];

/// What the reader holds: the call's bytes up to the hold, the byte the hold then grows by, and
/// the bytes that end it.
const HOLDS: [(&str, &str, &str); 7] = [
    // The header before its brace.
    ("call:", "a", "{"),
    // A key before its colon.
    ("call:f{", "a", ":1}"),
    // A bare value before its end.
    ("call:f{k:", "1", "}"),
    // The whitespace where a key stands,
    ("call:f{", " ", "}"),
    // where a value stands,
    ("call:f{k:", " ", "1}"),
    // after a value,
    ("call:f{k:[]", " ", "}"),
    // and after the arguments, between two pieces of text.
    ("call:f{}x", " ", "x"),
];

/// The bytes of one delta of a hold.
const PIECE: usize = 16;

/// The deltas of one hold: enough for the square to show, since a copy of the bytes held at
/// every delta would allocate a thousand times the bytes fed.
const PIECES: usize = 2048;

/// The bytes a hold may allocate for each byte fed: a buffer that grows by doubling allocates
/// under four, and the engine's own share does not grow with the hold.
const BOUND: usize = 8;

/// An engine of `table` that has read `start`.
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

/// The bytes allocated while `deltas` are fed.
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

/// The scanner hands a call its bytes piece by piece, each marker a piece of its own, so one
/// delta that repeats the opening marker is as many pieces as it holds markers: the header
/// they are held in is fed as often inside the one delta.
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
