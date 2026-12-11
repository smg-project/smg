//! The cases of an encode request's rule under a scorer that orders a
//! side of its pair by a figure it takes over that side's rows
//! ([`Scorer::orders_by_its_rows`](crate::engine::Scorer::orders_by_its_rows)):
//! the pair's own hold stands ahead of its first decision
//! ([`pair::Ahead`]), over the pair's two of the request's three lists,
//! with the item it carries or with none.

use super::*;

/// What one encode request's rule is asked of, in order, over three
/// prefills, three decodes and two encoders, under the encode document of
/// the presets `encode`, `prefill` and `decode`: a request that carries one
/// item where `item` says so, and one with its three lists alone else.
/// Beside it, what a held call asks: every prefill and every decode in its
/// list's order, then the pick's two workers. And the pick's two alone.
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

/// Under a scorer that orders a side of its pair by its rows, an encode
/// request's rule is asked of every prefill and then of every decode ahead
/// of the first decision, and of the pick's two workers behind it, with an
/// item or with none: whichever side's profile holds the scorer. No
/// encoder is asked, and the encoders' profile holds no request: under
/// `least_load` there and `random` on the pair's two sides, the rule is
/// asked of the pick's two workers alone. So it is under `power_of_two`
/// on the pair's two sides, whose picker draws two rows.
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
