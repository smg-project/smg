//! The cases of a pair under hash rings with a bounded-load rule whose
//! request states a route's rule: which workers each side's bound counts,
//! and which the rule is asked of.

use super::*;

/// One state of
/// [`a_pairs_bounded_ring_reads_its_bound_over_the_workers_a_routes_rule_takes`]:
/// the requests the three workers of one list hold, in the ring's order
/// from the request's place, the one of them the route's rule refuses, and
/// the one that side of the pair goes to.
type Ruled = ([usize; 3], Option<usize>, usize);

/// The lent ring's order ([`ring_of`]), the two lists mixed: a prefill
/// (`true`) or a decode, by its place in its list.
const ORDER: [(bool, usize); 6] = [
    (false, 1),
    (true, 2),
    (false, 0),
    (true, 0),
    (true, 1),
    (false, 2),
];

/// The keys each state is asked under: their places start the ring's walk
/// at more than one worker.
const KEYS: [&str; 6] = ["conv-1", "conv-2", "conv-3", "conv-4", "conv-5", "conv-6"];

/// A fresh engine under the stock pair document of the preset `ring` on
/// both sides.
fn pairs_under(ring: &str) -> &'static InProcess {
    let document = PolicySpec::pair_presets(ring, ring);
    hosted(engine_of(&document.expect("the pair presets")))
}

/// A lent ring that names the six workers of `lists` in [`ORDER`].
fn ring_of(lists: &Lists) -> Lent {
    let address = |&(prefill, at): &(bool, usize)| {
        let list = if prefill {
            &lists.prefills
        } else {
            &lists.decodes
        };
        list[at].url().to_owned()
    };
    Lent(ORDER.iter().map(address).collect())
}

/// The places of one list's three workers (the prefills' where `prefills`)
/// in the order the walk of the ring reaches them from where `key` stands.
fn along(ring: &Lent, key: &str, prefills: bool) -> [usize; 3] {
    let place = ring.head_position(Head::Text(key));
    let start = (place.expect("a lender of heads") % 6) as usize;
    let reached = ORDER.iter().cycle().skip(start).take(6);
    let own = reached.filter(|side| side.0 == prefills);
    let places: Vec<usize> = own.map(|side| side.1).collect();
    places.try_into().expect("three workers a list")
}

/// `lists` without the worker at `place` of one list (the prefills' where
/// `prefills`): the same workers, published anew.
fn without(lists: &Lists, prefills: bool, place: usize) -> Lists {
    let kept = |list: &Arc<[Arc<dyn Worker>]>, cut: bool| -> Arc<[Arc<dyn Worker>]> {
        let stay = list
            .iter()
            .enumerate()
            .filter(|(at, _)| !cut || *at != place);
        stay.map(|(_, worker)| Arc::clone(worker)).collect()
    };
    let prefill_list = kept(&lists.prefills, prefills);
    let decode_list = kept(&lists.decodes, !prefills);
    let published = [&prefill_list, &decode_list].map(|list| PublishedList::new(Arc::clone(list)));
    Lists {
        prefills: prefill_list,
        decodes: decode_list,
        published,
    }
}

/// Under rings with a bounded-load rule a pair that states a route's rule
/// is placed as the gateway's own pair selection places it. That selection
/// narrows each of its two lists by the route's filter ahead of that
/// side's policy (the `admitted` test of `pair_pass`,
/// `model_gateway/src/routers/common/placement.rs`, lines 4338 to 4343 at
/// 92e670f989), and hands the policy the workers that are left (lines 4535
/// to 4536 for the prefills, line 4598 for the decodes). So a side's mean,
/// its bound and its place's owner are those workers'
/// (`load_ok` and `find_worker_with_load_balance` in
/// `model_gateway/src/policies/prefix_hash.rs`).
///
/// Three prefills and three decodes stand on the lent ring, the two lists
/// mixed, and every prefill pairs with every decode. One list's workers
/// hold a state's requests and the rule refuses one of them. The other
/// list is idle and the rule takes its every worker: that side goes to its
/// place's owner. Under the preset's rule a worker is past the bound where
/// it holds more requests than the mean and ten more, the request counted
/// in the mean.
///
/// In the first state the rule refuses the place's owner, which is idle.
/// The next worker of the list on the ring holds 30 requests and the third
/// none. The bound over the rule's two is 25.5: the next worker is passed
/// over, and the third takes the request. Over all three the bound is
/// 20.3.
///
/// In the second the rule refuses the third worker, which holds 60
/// requests. The owner holds 24 and the next worker none. The bound over
/// the rule's two is 22.5: the owner is passed over, and the next worker
/// takes the request. Over all three the bound is 38.3, and the owner
/// keeps the key.
///
/// In the third the rule refuses the third worker, which is idle. The
/// owner holds 40 requests and the next worker 38. The bound over the
/// rule's two is 49.5, and the owner takes the request. Over all three
/// the bound is 36.3.
///
/// The last is the first with no rule: the side goes to the owner.
///
/// Each state that states a rule is asked a second time, over lists that
/// hold the rule's workers alone with no rule stated. The pair goes to the
/// same two workers there: what a state expects is the rings' own answer
/// over those lists.
///
/// Each state is asked on the prefills and on the decodes, under six keys.
/// A failure names each ask that parts, with the steps of the ring's walk
/// to the worker each side went to.
#[test]
fn a_pairs_bounded_ring_reads_its_bound_over_the_workers_a_routes_rule_takes() {
    const STATES: [Ruled; 4] = [
        ([0, 30, 0], Some(0), 2),
        ([24, 0, 60], Some(2), 1),
        ([40, 38, 0], Some(2), 0),
        ([0, 30, 0], None, 0),
    ];
    let engine = pairs_under("prefix_hash");
    // Where the two sides of a pair of `key` go in a state of one list
    // (the prefills' where `prefills`): each as the steps of the ring's
    // walk from the request's place to its worker, among its own list's
    // workers. `alone` lists the rule's workers and states no rule. Each
    // ask is made over workers of its own.
    let asked = |key: &str, prefills: bool, (held, refused, _): Ruled, alone: bool| {
        let lists = Lists::of(3, 3);
        let ring = ring_of(&lists);
        let walks = [along(&ring, key, true), along(&ring, key, false)];
        let (list, walk) = if prefills {
            (&lists.prefills, walks[0])
        } else {
            (&lists.decodes, walks[1])
        };
        for (steps, requests) in held.into_iter().enumerate() {
            (0..requests).for_each(|_| list[walk[steps]].increment_load());
        }
        let refused = refused.map(|steps| walk[steps]);
        let barred = refused.map(|place| worker_id(list[place].as_ref()));
        let admits = |worker: &dyn Worker| barred != Some(worker_id(worker));
        let narrowed = refused.filter(|_| alone);
        let narrowed = narrowed.map(|place| without(&lists, prefills, place));
        let lent = narrowed.as_ref().unwrap_or(&lists);
        let classes = lent.every();
        let rule: Option<WorkerRule<'_>> = (refused.is_some() && !alone).then_some(&admits);
        let headers = [("x-smg-routing-key", key)];
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            admits: rule,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lent.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        let (prefill, decode) = lists.places(&placement);
        let steps = |walk: [usize; 3], place: usize| walk.iter().position(|&at| at == place);
        [steps(walks[0], prefill), steps(walks[1], decode)]
    };
    let mut parted = Vec::new();
    for prefills in [true, false] {
        for key in KEYS {
            for (at, state) in STATES.into_iter().enumerate() {
                // The state's list goes where the state says, and the
                // other list, idle and whole, to its place's owner.
                let takes = if prefills {
                    [Some(state.2), Some(0)]
                } else {
                    [Some(0), Some(state.2)]
                };
                let side = if prefills { "prefills" } else { "decodes" };
                let went = asked(key, prefills, state, false);
                if went != takes {
                    parted.push(format!("{side}, {key}, state {at}: went to {went:?}"));
                }
                if state.1.is_some() {
                    let went = asked(key, prefills, state, true);
                    if went != takes {
                        parted.push(format!(
                            "{side}, {key}, state {at}, the rule's workers alone: {went:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(parted.is_empty(), "{parted:#?}");
    let lists = Lists::of(3, 3);
    let ring = ring_of(&lists);
    let walks: BTreeSet<[usize; 3]> = KEYS.iter().map(|key| along(&ring, key, false)).collect();
    assert!(walks.len() > 1, "every key's walk starts at one worker");
}

/// Under rings with a bounded-load rule a pair's rule is asked of every
/// worker of its two lists ahead of the decision, the prefills' first and
/// each list in its order, and of the decision's two picks behind that, as
/// under a picker that takes turns. The rings with no such rule hold no
/// pair: the rule is asked of the two picks alone.
#[test]
fn a_pairs_bounded_ring_asks_a_routes_rule_of_both_lists_ahead() {
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let ring = ring_of(&lists);
    let asked = RefCell::new(Vec::new());
    let rule = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        true
    };
    let headers = [("x-smg-routing-key", "conv-1")];
    let request = PlaceRequest {
        headers: &headers,
        ring: Some(&ring),
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placed = |engine: &'static InProcess| {
        let placement = engine.place(&request).expect("a placement");
        let (prefill, decode) = lists.places(&placement);
        [prefill, decode]
    };
    let at = placed(pairs_under("prefix_hash"));
    let ahead = turns::calls_of(&lists, 3, at);
    assert_eq!(*asked.borrow(), ahead, "the two lists, then the picks");

    asked.borrow_mut().clear();
    let at = placed(pairs_under("consistent_hashing"));
    let picks = [lists.prefill_id(at[0]), lists.decode_id(at[1])];
    assert_eq!(*asked.borrow(), picks, "the two picks alone");
}
