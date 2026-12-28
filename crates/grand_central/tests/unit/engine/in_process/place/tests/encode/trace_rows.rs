use super::{super::pair::trace_rows::best_rows, *};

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
    let alone = placed(engine, &request);
    let named = best_rows(&alone);
    assert!(named.contains(&"3"), "its prefills' best rows: {named:?}");

    let mut document = PolicySpec::pair_presets(preset, preset).expect("presets");
    document.generation = 1;
    let pairs = hosted(engine_of(&document));
    let pair = PlaceRequest::of(MODEL, WorkerLists::Pair(three.lists(said).pair));
    assert_eq!(
        best_rows(&placed(pairs, &pair)),
        ["0"],
        "the pair names none"
    );

    assert_eq!(best_rows(&placed(engine, &request)), named);
}
