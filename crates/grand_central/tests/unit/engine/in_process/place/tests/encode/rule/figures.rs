use super::*;

/// Returns the workers the rule is asked of, in order, then what a held call asks (both lists in
/// order, then the pick's two workers), then the pick's two alone.
fn asked_under(presets: [&str; 3], item: bool) -> [Vec<WorkerId>; 3] {
    let [encode, prefill, decode] = presets;
    let mut document = PolicySpec::epd_presets(encode, prefill, decode).expect("the presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let three = Three::of([3, 3, 2], |_, _| false);
    let asked = RefCell::new(Vec::new());
    let rule = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        true
    };
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let lists = three.lists((&[PLAIN; 2], &[1, 1, 1]));
    let request = PlaceRequest {
        admits: Some(&rule),
        encode: item.then_some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    };
    let placement = engine.place(&request).expect("a placement");
    let (prefill, decode, encoders) = three.places(&placement);
    assert_eq!(encoders.len(), usize::from(item), "an encoder an item");
    let pick = [(0, prefill), (1, decode)];
    let lists = (0..2).flat_map(|list| (0..3).map(move |place| (list, place)));
    let id = |(list, place): (usize, usize)| three.id(list, place);
    let held = lists.chain(pick).map(id).collect();
    [asked.into_inner(), held, pick.map(id).to_vec()]
}

#[test]
fn an_encode_requests_rule_is_asked_of_its_pairs_lists_ahead_under_a_scorer_that_orders_a_side_by_its_rows(
) {
    let sides = [
        ["random", "least_load", "random"],
        ["random", "random", "least_load"],
        ["random", "bucket", "random"],
    ];
    for (kind, item) in [("one item", true), ("no item", false)] {
        for presets in sides {
            let [asked, held, _] = asked_under(presets, item);
            assert_eq!(
                asked, held,
                "{kind}, {presets:?}: both lists, then the pick"
            );
        }
        let unheld = [
            ["least_load", "random", "random"],
            ["random", "power_of_two", "power_of_two"],
        ];
        for presets in unheld {
            let [asked, _, pick] = asked_under(presets, item);
            assert_eq!(asked, pick, "{kind}, {presets:?}: the pick alone");
        }
    }
}
