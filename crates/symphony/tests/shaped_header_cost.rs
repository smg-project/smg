//! A call opener that no header follows costs what its bytes cost. A shaped call's header is
//! read by a pattern after the opener and held while it is undecided, up to the table's hold
//! cap. Two pins:
//! - an answer that repeats the opener and never writes a header allocates in proportion to the
//!   bytes fed, not the cap's bytes for each opener;
//! - the matcher of a header asks the allocator as often whatever the length of its program.
//!
//! A separate executable, so it can declare the counting allocator the pins need.

#![expect(
    unsafe_code,
    reason = "a global allocator that counts the bytes allocated"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::Arc,
};

use symphony::{
    formats::Table,
    shape::{Atom, Class, Matcher, Pattern, Slot, Verdict},
    Declared, Engine, Event, Events, Input, Parser,
};

struct Counting;

thread_local! {
    /// Bytes this thread asked of the allocator, so tests run side by side count their own.
    /// A constant without a destructor, so the count is reached from the allocator without one.
    static ALLOCATED: Cell<usize> = const { Cell::new(0) };
    /// The times the thread asked the allocator for room, new or grown.
    static ASKED: Cell<usize> = const { Cell::new(0) };
}

fn count(bytes: usize) {
    ALLOCATED.with(|count| count.set(count.get() + bytes));
    ASKED.with(|count| count.set(count.get() + 1));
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

/// Tables whose header reads on over its opener written again, with that opener: `muse_spark`'s
/// header names the tool behind other attributes, `gpt_oss`'s begins with the tool's name.
const TABLES: [(&str, &str); 2] = [("muse_spark", "<atem:invoke"), ("gpt_oss", "to=functions.")];

/// What each opener is written behind: nothing, or a tool's name and a blank, which the previous
/// opener's header reads past and a new header reads as its own name.
const NAMES: [&str; 2] = ["", "lookup_the_current_weather_in_a_city "];

/// The openers of one answer: their bytes pass the header's hold cap, so the cap decides the
/// header of most of them and the end of the stream none.
const OPENERS: usize = 1024;

/// The bytes an answer may allocate for each byte fed. Measured at most: 63.6 for `muse_spark`,
/// 30 for `gpt_oss`; when every opener handed its header's bytes back for the next to copy and
/// read again, a run allocated 1,314 to 3,313 for each byte fed.
const BOUND: usize = 64;

#[test]
fn an_opener_repeated_with_no_header_allocates_in_proportion_to_the_bytes_fed() {
    for (table, opener) in TABLES {
        for name in NAMES {
            let one = format!("{name}{opener}");
            let text = one.repeat(OPENERS - 1);
            for whole in [true, false] {
                let pieces: Vec<&str> = if whole {
                    vec![text.as_str()]
                } else {
                    vec![one.as_str(); OPENERS - 1]
                };
                let mut out = Events::new();
                let named = Table::named(table).expect("a table of the crate");
                let mut engine = engine(named, opener, &mut out);
                let bytes = allocated(&mut engine, &pieces, &mut out);
                assert!(
                    bytes <= BOUND * text.len(),
                    "{table} {name:?}, whole {whole}: {OPENERS} openers allocated {bytes} bytes \
                     for {} bytes fed",
                    text.len()
                );
                assert!(
                    !out.iter()
                        .any(|event| matches!(event, Event::ToolCallStart { .. })),
                    "{table} {name:?}, whole {whole}: no call starts without its header"
                );
            }
        }
    }
}

/// The letters a header begins with, an atom each, before the tool's name: the instructions of
/// its program grow with them, and nothing else of the header does.
const LETTERS: [usize; 3] = [8, 64, 512];

/// The times the allocator is asked while the matcher of a header that begins with `letters`
/// letters is built and reads that header whole.
fn asked(letters: usize) -> usize {
    let word = Class::new([('a', 'z'), ('_', '_')], false);
    let name = Atom::Run {
        class: word.clone(),
        min: 1,
        max: None,
        greedy: true,
        capture: Some(Slot::Name),
    };
    let header = Pattern(
        (0..letters)
            .map(|_| Atom::Lit("x".into()))
            .chain([name, Atom::Lit(":".into())])
            .collect(),
    );
    let text = format!("{}get_weather:", "x".repeat(letters));
    let before = ASKED.with(Cell::get);
    let mut matcher = Matcher::new(&header, &[], &word, None);
    let verdict = matcher.feed(&text);
    let asked = ASKED.with(Cell::get) - before;
    assert!(
        matches!(verdict, Verdict::Matched(_)),
        "a header of {letters} letters is read: {verdict:?}"
    );
    asked
}

#[test]
fn a_header_of_a_longer_program_asks_the_allocator_as_often() {
    let [short, longer @ ..] = LETTERS;
    let once = asked(short);
    for letters in longer {
        assert_eq!(
            asked(letters),
            once,
            "a header of {letters} letters asks as often as one of {short}"
        );
    }
}
