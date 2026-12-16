//! A round-robin pair turns each side by the key its list made once, as the
//! fold over every kept row turns it.

use super::*;

fn stock() -> &'static InProcess {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

/// Places 64 requests and answers each one's prefill and decode places.
fn placed(
    engine: &'static InProcess,
    request: &PlaceRequest<'_>,
    lists: &Lists,
) -> Vec<(usize, usize)> {
    (0..64)
        .map(|_| lists.places(&engine.place(request).expect("a pair of the lists")))
        .collect()
}

/// Whether each place is the one after the place before it in `cycle`.
fn turns(places: &[usize], cycle: &[usize]) -> bool {
    let at = |place: usize| cycle.iter().position(|&listed| listed == place);
    places.windows(2).all(|two| match (at(two[0]), at(two[1])) {
        (Some(from), Some(to)) => (from + 1) % cycle.len() == to,
        _ => false,
    })
}

/// Places 64 pairs under `classes` and `admits`, and asserts each side
/// steps through its `cycle` of places one place a decision.
fn assert_turns(
    lists: &Lists,
    classes: &PartnerClasses,
    admits: Option<WorkerRule<'_>>,
    [prefill_cycle, decode_cycle]: [&[usize]; 2],
) {
    let pair = lists.under(classes, &Open);
    let request = PlaceRequest {
        admits,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let both = placed(stock(), &request, lists);
    let (prefills, decodes): (Vec<_>, Vec<_>) = both.iter().copied().unzip();
    assert!(turns(&prefills, prefill_cycle), "prefills: {prefills:?}");
    assert!(turns(&decodes, decode_cycle), "decodes: {decodes:?}");
}

#[test]
fn a_pair_that_keeps_every_row_turns_each_side_as_the_fold_does() {
    for pool in [2, 8, 64] {
        let lists = Lists::of(pool, pool);
        let every: Vec<usize> = (0..pool).collect();
        assert_turns(&lists, &lists.every(), None, [&every, &every]);
    }
}

#[test]
fn a_pair_with_a_refused_decode_turns_the_rest() {
    let lists = Lists::of(8, 8);
    let refused = lists.decode_id(0);
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let every: Vec<usize> = (0..8).collect();
    assert_turns(&lists, &lists.every(), Some(&admits), [&every, &every[1..]]);
}

#[test]
fn a_pair_whose_classes_narrow_its_decodes_turns_the_narrowed_set() {
    let lists = Lists::of(8, 8);
    let half: Vec<u32> = (0..4).collect();
    let classes = PartnerClasses::number(8, (0..8).map(|_| &half[..]));
    let every: Vec<usize> = (0..8).collect();
    assert_turns(&lists, &classes, None, [&every, &every[..4]]);
}
