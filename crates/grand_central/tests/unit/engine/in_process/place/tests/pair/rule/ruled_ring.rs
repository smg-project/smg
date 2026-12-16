//! A bounded ring must compute each side's bound over the workers the route accepts.

use super::*;

/// Request counts in one side's ring order from the key, then the optional refusal
/// and expected pick as offsets in the same walk.
type Ruled = ([usize; 3], Option<usize>, usize);

/// Each entry pairs a side (`true` for prefill) with an index in that side's list.
const ORDER: [(bool, usize); 6] = [
    (false, 1),
    (true, 2),
    (false, 0),
    (true, 0),
    (true, 1),
    (false, 2),
];

/// The keys must start the walk at more than one worker.
const KEYS: [&str; 6] = ["conv-1", "conv-2", "conv-3", "conv-4", "conv-5", "conv-6"];

fn pairs_under(ring: &str) -> &'static InProcess {
    let document = PolicySpec::pair_presets(ring, ring);
    hosted(engine_of(&document.expect("the pair presets")))
}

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

/// List indices in the order the ring visits this side from `key`.
fn along(ring: &Lent, key: &str, prefills: bool) -> [usize; 3] {
    let place = ring.head_position(Head::Text(key));
    let start = (place.expect("a lender of heads") % 6) as usize;
    let reached = ORDER.iter().cycle().skip(start).take(6);
    let own = reached.filter(|side| side.0 == prefills);
    let places: Vec<usize> = own.map(|side| side.1).collect();
    places.try_into().expect("three workers a list")
}

/// Republish the remaining workers without changing their identities.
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

#[test]
fn a_pairs_bounded_ring_reads_its_bound_over_the_workers_a_routes_rule_takes() {
    // In each case with a refusal, counting all three workers would change the pick.
    const STATES: [Ruled; 4] = [
        ([0, 30, 0], Some(0), 2),
        ([24, 0, 60], Some(2), 1),
        ([40, 38, 0], Some(2), 0),
        ([0, 30, 0], None, 0),
    ];
    let engine = pairs_under("prefix_hash");
    // Compare offsets in each side's original walk using fresh workers per call.
    // With `alone`, omit any refused worker from the list and supply no rule.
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
                // The other side is idle and intact, so its first worker on the walk wins.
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
