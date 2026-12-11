//! The case of an encode request under hash rings with a bounded-load rule
//! whose request states a route's rule: the pair's own hold stands ahead of
//! its first decision ([`pair::Ahead`]), by the rings' word.

use super::*;

/// The calls of its rule one encode request pays, and the places in its
/// pair's two lists it is placed on, under the stock encode document whose
/// pair's two sides stand under the preset `ring`. The request carries one
/// item where `item` says so, and its three lists alone otherwise. Its
/// rule takes every worker.
fn asked_under(ring: &str, three: &Three, item: bool) -> (Vec<WorkerId>, [usize; 2]) {
    let document = PolicySpec::epd_presets("power_of_two", ring, ring).expect("the presets");
    let engine = hosted(engine_of(&document));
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
    let calls = asked.borrow().clone();
    (calls, [prefill, decode])
}

/// Under rings with a bounded-load rule an encode request's rule is asked
/// of every prefill and of every decode ahead of the first decision, each
/// list in its order, and of the pair's two picks behind that, as under a
/// picker that takes turns: with the item it carries, and with none. It is
/// asked of no encoder. The rings with no such rule hold no request: the
/// rule is asked of the two picks alone.
#[test]
fn an_encode_request_under_bounded_rings_asks_its_rule_of_its_pairs_lists_ahead() {
    for (kind, item) in [("one item", true), ("no item", false)] {
        let three = Three::of([3, 3, 2], |_, _| false);
        let picks = |at: [usize; 2]| vec![three.id(0, at[0]), three.id(1, at[1])];
        let lists = (0..2).flat_map(|list| (0..3).map(move |place| (list, place)));
        let lists: Vec<WorkerId> = lists.map(|(list, place)| three.id(list, place)).collect();

        let (asked, at) = asked_under("prefix_hash", &three, item);
        let ahead = [lists, picks(at)].concat();
        assert_eq!(asked, ahead, "{kind}: the two lists, then the picks");

        let (asked, at) = asked_under("consistent_hashing", &three, item);
        assert_eq!(asked, picks(at), "{kind}: the two picks alone");
    }
}
