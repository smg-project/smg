//! The best rows of an encode request's trace on a thread whose last
//! decision was a pair's that named none.

use super::{super::pair::trace_rows::best_rows, *};

/// An encode request's decision names its best rows whatever its thread
/// decided last. A pair kept behind a placement, under a document with no
/// reader of them, states that nobody reads its best rows. The thread's
/// buffers, which an encode request's decision shares with a pair's, keep
/// the word of their last decision: the encode request's decision states
/// its own, and its trace reads as it does on a thread that placed no
/// pair.
#[test]
fn an_encode_request_names_its_best_rows_behind_a_pair_that_named_none() {
    let preset = "least_load";
    let three = Three::of([4, 4, 1], |_, _| true);
    let said: Said<'_> = (&[PLAIN], &[1; 4]);
    let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("the presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let keys = [Identity::plain("01")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = asking(three.lists(said), items);
    let placed = |engine: &'static InProcess, request: &PlaceRequest<'_>| {
        format!("{:?}", engine.place(request).expect("a placement"))
    };
    // The thread has placed no pair yet: what an encode request names.
    let alone = placed(engine, &request);
    let named = best_rows(&alone);
    assert!(named.contains(&"3"), "its prefills' best rows: {named:?}");

    // A pair under the same presets, kept behind its placement.
    let mut document = PolicySpec::pair_presets(preset, preset).expect("presets");
    document.generation = 1;
    let pairs = hosted(engine_of(&document));
    let pair = PlaceRequest::of(MODEL, WorkerLists::Pair(three.lists(said).pair));
    assert_eq!(
        best_rows(&placed(pairs, &pair)),
        ["0"],
        "the pair names none"
    );

    // The encode request behind it names what it named.
    assert_eq!(best_rows(&placed(engine, &request)), named);
}
