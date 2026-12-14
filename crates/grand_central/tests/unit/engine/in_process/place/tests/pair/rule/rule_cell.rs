//! The cases of the cell a host lends beside a route's rule
//! ([`RuleCell`], [`PlaceRequest::admits_kept`]). Under a picker that
//! takes turns a pair's rule is asked of its two lists ahead of the
//! call's first decision ([`Ahead`]). With a cell lent, the first request
//! asks, the cell keeps the places the rule takes of each list, and a
//! later request is held to them with no ask of either list ahead.
//!
//! A build with debug assertions asks both lists again at every request
//! and holds the cell to the answer, so these cases count a rule's calls
//! by the build they run in.

use super::{
    turns::{calls_of, id_at, placed_by, turning},
    *,
};

/// The places in its two lists one pair of `engine` is placed on over
/// `lists`, under `admits`, its route's rule, lent with `cell`.
fn placed_kept(
    engine: &'static InProcess,
    lists: &Lists,
    admits: WorkerRule<'_>,
    cell: &RuleCell,
) -> [usize; 2] {
    let classes = lists.every();
    let request = PlaceRequest {
        admits: Some(admits),
        admits_kept: Some(cell),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placement = engine.place(&request).expect("a placement");
    let (prefill, decode) = lists.places(&placement);
    [prefill, decode]
}

/// What `cell` says it keeps of the prefills and of the decodes: `None`
/// for a list its rule was not asked of yet, `Some(None)` for one of
/// which the rule refused no worker, and else how many places it keeps.
fn kept(cell: &RuleCell) -> String {
    format!("{cell:?}")
}

/// [`kept`]'s words for a cell that keeps `prefills` and `decodes`.
fn keeps(prefills: &str, decodes: &str) -> String {
    format!("RuleCell {{ prefills: {prefills}, decodes: {decodes} }}")
}

/// A pair that lends a cell with its rule takes the turns it took with
/// none. Over three prefills and three decodes that all pair, whichever
/// worker of either list the rule refuses: six such pairs in a row go to
/// that list's two others turn about and to the other list's three in
/// its order, and 600 more go 300 and 300 on the first list and 200, 200
/// and 200 on the second. The cell keeps two places of the list the rule
/// narrows, and no list of the one it takes whole. Run 600 times with two
/// pairs of no rule ahead of each ruled one, the pairs with no rule keep
/// the narrowed list's turns to themselves.
#[test]
fn a_ruled_pair_that_lends_a_cell_takes_the_turns_it_took_with_none() {
    let narrowed = ["Some(Some(2))", "Some(None)"];
    for list in 0..2 {
        for refused in 0..3 {
            let case = format!("list {list}, {refused} refused");
            let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
            let rule = id_at(&lists, list, refused);
            let admits = |worker: &dyn Worker| worker_id(worker) != rule;
            let placed = || placed_kept(engine, &lists, &admits, &cell);
            holds_the_turn_among_the_rules_workers(&case, list, refused, placed);
            let whole = narrowed[1 - list];
            assert_eq!(kept(&cell), keeps(narrowed[list], whole), "{case}");

            let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
            let rule = id_at(&lists, list, refused);
            let admits = |worker: &dyn Worker| worker_id(worker) != rule;
            let placed = |ruled: bool| {
                if ruled {
                    placed_kept(engine, &lists, &admits, &cell)
                } else {
                    placed_by(engine, &lists, None)
                }
            };
            holds_no_turn_of_the_narrowed_list(&case, list, refused, placed);
        }
    }
}

/// The first request that lends a cell asks its rule of both lists, each
/// worker once, and the cell keeps the places the rule takes. A later
/// request asks the rule of its pick's two workers alone. Over four
/// prefills and four decodes with the second and the third of each
/// refused, six pairs go to the first and the fourth of each list turn
/// about. The first pays ten calls of its rule: the eight workers, then
/// the pick's two. Each of the five behind it pays the pick's two, and in
/// a build with debug assertions the eight ahead of them again.
#[test]
fn a_cell_is_filled_by_its_first_request_and_read_by_the_later_ones() {
    let (engine, lists, cell) = (turning(), Lists::of(4, 4), RuleCell::new());
    let refused = [(0, 1), (0, 2), (1, 1), (1, 2)].map(|(list, place)| id_at(&lists, list, place));
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        !refused.contains(&worker_id(worker))
    };
    assert_eq!(kept(&cell), keeps("None", "None"), "an empty cell");
    let six: Vec<[usize; 2]> = (0..6)
        .map(|_| placed_kept(engine, &lists, &admits, &cell))
        .collect();
    assert_eq!(kept(&cell), keeps("Some(Some(2))", "Some(Some(2))"));
    for list in 0..2 {
        let turns: Vec<usize> = six.iter().map(|at| at[list]).collect();
        let (one, other) = (turns[0], turns[1]);
        assert!(
            [one, other] == [0, 3] || [one, other] == [3, 0],
            "list {list}: {turns:?}"
        );
        let about = [one, other, one, other, one, other];
        assert_eq!(turns, about, "list {list}");
    }
    // The asks ahead a request behind the first is spared: none of them
    // where the build's own check asks both lists again.
    let spared = |nth: usize| {
        if nth == 0 || cfg!(debug_assertions) {
            0
        } else {
            8
        }
    };
    let calls: Vec<WorkerId> = (0..)
        .zip(&six)
        .flat_map(|(nth, &at)| calls_of(&lists, 4, at).into_iter().skip(spared(nth)))
        .collect();
    assert_eq!(*asked.borrow(), calls, "the two lists once, then each pick");
}

/// A rule that takes every worker keeps no list in its cell: the cell
/// says of each list that the rule refused no worker of it. Six such
/// pairs over three prefills and three decodes go to each list's workers
/// in its order, twice round, as with no cell. The first pays eight calls
/// of its rule, and each behind it the pick's two: 18 calls in all, and
/// 48 in a build with debug assertions.
#[test]
fn a_rule_that_takes_every_worker_keeps_no_place_in_its_cell() {
    let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
    let asked = Cell::new(0);
    let everyone = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    let six: Vec<[usize; 2]> = (0..6)
        .map(|_| placed_kept(engine, &lists, &everyone, &cell))
        .collect();
    let in_turn: Vec<[usize; 2]> = (0..6)
        .map(|turn| [(six[0][0] + turn) % 3, (six[0][1] + turn) % 3])
        .collect();
    assert_eq!(six, in_turn);
    assert_eq!(kept(&cell), keeps("Some(None)", "Some(None)"));
    let calls = if cfg!(debug_assertions) { 48 } else { 18 };
    assert_eq!(asked.get(), calls);
}

/// A cell is read where its caller states no place of either list: it
/// keeps the rule's word of a list whole. A pair whose caller states the
/// last three of four prefills, under a rule that refuses the third, is
/// held as with no cell: six pairs go to the second and the fourth turn
/// about, the rule is never asked of the first, and the cell stays empty.
#[test]
fn a_cell_is_not_read_where_its_caller_states_places() {
    let (engine, lists, cell) = (turning(), Lists::of(4, 3), RuleCell::new());
    let (first, third) = (lists.prefill_id(0), lists.prefill_id(2));
    let of_first = Cell::new(0);
    let narrows = |worker: &dyn Worker| {
        let id = worker_id(worker);
        if id == first {
            of_first.set(of_first.get() + 1);
        }
        id != third
    };
    let stated: &[u32] = &[1, 2, 3];
    let classes = lists.every();
    let placed = |_| {
        let pair = PairLists {
            prefill_places: Some(stated),
            ..lists.under(&classes, &Open)
        };
        let request = PlaceRequest {
            admits: Some(&narrows),
            admits_kept: Some(&cell),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        let placement = engine.place(&request).expect("a placement");
        lists.places(&placement).0
    };
    let six: Vec<usize> = (0..6).map(placed).collect();
    let (one, other) = (six[0], six[1]);
    assert!([one, other] == [1, 3] || [one, other] == [3, 1], "{six:?}");
    assert_eq!(six, [one, other, one, other, one, other]);
    assert_eq!(of_first.get(), 0, "no worker outside the stated places");
    assert_eq!(kept(&cell), keeps("None", "None"));
}

/// A cell is read where the hold stands, and nowhere else. Under a pair
/// document whose pickers keep no order and draw two rows, a rule that
/// takes every worker of three prefills and three decodes is asked of the
/// pick's two workers alone, and the cell lent with it stays empty.
#[test]
fn a_cell_is_not_read_under_pickers_that_keep_no_order() {
    let mut document = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let (lists, cell) = (Lists::of(3, 3), RuleCell::new());
    let asked = Cell::new(0);
    let every = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    placed_kept(engine, &lists, &every, &cell);
    assert_eq!(asked.get(), 2, "the pick's two workers");
    assert_eq!(kept(&cell), keeps("None", "None"));
}

/// The cell's road reads the pair's own two profiles, where the call's
/// opening reads the document's mark alone. Under a document one of whose
/// pickers takes turns, a pair whose binding's two profiles hold no pair
/// reads no cell: a rule that takes every worker of three prefills and
/// three decodes is asked of the pick's two workers alone, and the cell
/// lent with it stays empty.
#[test]
fn a_cell_is_not_read_where_another_profiles_picker_takes_turns() {
    let mut document = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    document.generation = 1;
    let mut lent = PolicySpec::preset("round_robin").expect("a built-in preset");
    let unbound = lent.profiles.remove("round_robin");
    let unbound = unbound.expect("the preset's profile");
    document.profiles.insert("unbound".into(), unbound);
    let engine = hosted(engine_of(&document));
    let marked = engine.spec().engine().some_hold_a_pair();
    assert!(marked, "the unbound profile's picker takes turns");
    let (lists, cell) = (Lists::of(3, 3), RuleCell::new());
    let asked = Cell::new(0);
    let every = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    placed_kept(engine, &lists, &every, &cell);
    assert_eq!(asked.get(), 2, "the pick's two workers");
    assert_eq!(kept(&cell), keeps("None", "None"));
}

/// A rule that turns under its cell breaks its host's promise. The rule
/// is asked of each pick's two workers all the same, so no pair goes to a
/// worker it refuses now: where it still takes a kept place, the host
/// loses the evenness of its turns. Over
/// three prefills and three decodes the rule first refuses the first
/// decode, and the cell keeps the two others. Then it refuses the second
/// decode and takes the first: twelve pairs all go to the third decode,
/// the one kept place the rule still takes. None goes to the second,
/// which it refuses now, and none to the first, which the cell does not
/// keep.
///
/// A build with debug assertions looks at both lists again ahead of each
/// request, six calls here, and panics where the answer moved
/// ([`a_rule_that_turns_under_its_cell_is_caught_by_a_debug_build`]). So
/// this rule answers those six calls of a request as it answered at
/// first, and turns for the calls behind them: the calls a build with no
/// such check makes.
#[test]
fn a_rule_that_turns_under_its_cell_sends_no_pair_to_a_worker_it_refuses_now() {
    let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
    let decodes = [lists.decode_id(0), lists.decode_id(1)];
    let looks = if cfg!(debug_assertions) { 6 } else { 0 };
    // Whether the rule turned, and its calls in the request at hand.
    let (turned, asked) = (Cell::new(false), Cell::new(0));
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        let now = turned.get() && asked.get() > looks;
        worker_id(worker) != decodes[usize::from(now)]
    };
    let at = placed_kept(engine, &lists, &admits, &cell);
    assert_ne!(at[1], 0, "the first decode is refused");
    assert_eq!(kept(&cell), keeps("Some(None)", "Some(Some(2))"));
    turned.set(true);
    let placed = |_| {
        asked.set(0);
        placed_kept(engine, &lists, &admits, &cell)
    };
    let twelve: Vec<[usize; 2]> = (0..12).map(placed).collect();
    assert!(twelve.iter().all(|at| at[1] == 2), "{twelve:?}");
    assert_eq!(kept(&cell), keeps("Some(None)", "Some(Some(2))"));
}

/// A rule that turns from every place its cell keeps costs its host a
/// placement. Over three prefills and three decodes the rule first
/// refuses the first decode, and the cell keeps the two others. Then it
/// takes the first decode alone. A request that lends the cell is held to
/// the two kept places: the rule refuses each pick, and the call's asks
/// behind it find no kept place the rule takes. The request is shed with
/// no endpoint, under the rule's name, though the rule takes a decode.
/// The same request with no cell lent is placed on that decode: its rule
/// is asked of the three decodes ahead.
///
/// A build with debug assertions panics ahead of that request's first
/// decision. This rule answers its six calls as it answered at first, as
/// the rule of the case above does.
#[test]
fn a_rule_that_turns_from_every_kept_place_is_shed_where_no_cell_places() {
    let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
    let others = [lists.decode_id(1), lists.decode_id(2)];
    let first = lists.decode_id(0);
    let looks = if cfg!(debug_assertions) { 6 } else { 0 };
    // Whether the rule turned, and its calls in the request at hand.
    let (turned, asked) = (Cell::new(false), Cell::new(0));
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        let id = worker_id(worker);
        if turned.get() && asked.get() > looks {
            !others.contains(&id)
        } else {
            id != first
        }
    };
    let at = placed_kept(engine, &lists, &admits, &cell);
    assert_ne!(at[1], 0, "the first decode is refused");
    assert_eq!(kept(&cell), keeps("Some(None)", "Some(Some(2))"));
    turned.set(true);
    asked.set(0);
    let classes = lists.every();
    let request = PlaceRequest {
        admits: Some(&admits),
        admits_kept: Some(&cell),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    assert_eq!(kept(&cell), keeps("Some(None)", "Some(Some(2))"));
    // With no cell the rule is asked of the three decodes ahead, as it
    // answers now, and the pair goes to the one it takes.
    asked.set(looks);
    let at = placed_by(engine, &lists, Some(&admits));
    assert_eq!(at[1], 0, "the decode the rule takes now");
}

/// A build with debug assertions holds a host to its promise: it asks
/// the rule of both lists again at every request that lends a cell, and
/// panics where the rule takes other places than the cell keeps. The rule
/// first refuses the first of three decodes, then the second: the second
/// request's hold panics ahead of its first decision, so no pick is
/// issued for it, and the cell keeps what it kept.
#[cfg(debug_assertions)]
#[test]
fn a_rule_that_turns_under_its_cell_is_caught_by_a_debug_build() {
    let (engine, heard) = turns::turning_beside_in_order("decode");
    let (lists, cell) = (Lists::of(3, 3), RuleCell::new());
    let decodes = [lists.decode_id(0), lists.decode_id(1)];
    let refused = Cell::new(0);
    let admits = |worker: &dyn Worker| worker_id(worker) != decodes[refused.get()];
    placed_kept(engine, &lists, &admits, &cell);
    // What the decode side's picker heard, the one picker that hears.
    let leases = || -> Vec<(String, WorkerId)> {
        let pickers = heard.lock();
        pickers.iter().flat_map(|one| one.lock().clone()).collect()
    };
    let issued = leases();
    assert!(!issued.is_empty(), "the first pair's lease");
    refused.set(1);
    let classes = lists.every();
    let request = PlaceRequest {
        admits: Some(&admits),
        admits_kept: Some(&cell),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    let panic = placed.expect_err("the hold panics");
    let words = panic.downcast_ref::<&str>().copied();
    let words = words.or_else(|| panic.downcast_ref::<String>().map(String::as_str));
    let promise = "a rule lent with a cell takes the places its cell keeps";
    assert_eq!(words, Some(promise));
    assert_eq!(leases(), issued, "no decision was issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    assert_eq!(kept(&cell), keeps("Some(None)", "Some(Some(2))"));
}

/// Requests that lend one cell at once fill it together: each asks its
/// rule where the cell holds no word yet, none waits for another, and one
/// answer stays. Eight threads place 75 pairs each over three prefills
/// and three decodes, under a rule that refuses the first decode: the 600
/// go 300 and 300 on the two other decodes and 200, 200 and 200 on the
/// prefills, and the cell keeps the two decodes.
#[test]
fn requests_that_fill_one_cell_at_once_keep_one_answer() {
    let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
    let refused = lists.decode_id(0);
    let places = || {
        let admits = |worker: &dyn Worker| worker_id(worker) != refused;
        let placed = |_| placed_kept(engine, &lists, &admits, &cell);
        (0..75).map(placed).collect::<Vec<[usize; 2]>>()
    };
    let placed: Vec<[usize; 2]> = thread::scope(|scope| {
        let threads: Vec<_> = (0..8).map(|_| scope.spawn(places)).collect();
        let joined = threads.into_iter().map(|thread| thread.join());
        joined.flat_map(|done| done.expect("a thread")).collect()
    });
    let mut shares = [[0; 3]; 2];
    for at in &placed {
        shares[0][at[0]] += 1;
        shares[1][at[1]] += 1;
    }
    assert_eq!(shares, [[200; 3], [0, 300, 300]]);
    assert_eq!(kept(&cell), keeps("Some(None)", "Some(Some(2))"));
}

/// A pair that lends a cell with its rule takes no turn of either list
/// where the rule takes no worker of one, as with no cell: the cell's
/// word of the two lists is the hold's ([`Ahead`]). Run 600 times, two
/// pairs with no rule and then one whose rule takes no prefill, or no
/// decode: the pairs with no rule share each list evenly, 400, 400 and 400
/// over three and three, and each ruled pair is refused. The cell keeps no
/// place of the list the rule takes no worker of, and behind such prefills
/// the decodes are not asked.
#[test]
fn a_pair_that_lends_a_cell_takes_no_turn_where_its_rule_takes_no_worker_of_a_list() {
    let words = [
        keeps("Some(Some(0))", "None"),
        keeps("Some(None)", "Some(Some(0))"),
    ];
    for (list, word) in words.iter().enumerate() {
        let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
        let classes = lists.every();
        let none_of_it = |worker: &dyn Worker| {
            let id = worker_id(worker);
            (0..3).all(|place| id_at(&lists, list, place) != id)
        };
        let mut shares = [[0_usize; 3]; 2];
        for _ in 0..600 {
            for _ in 0..2 {
                let [prefill, decode] = placed_by(engine, &lists, None);
                shares[0][prefill] += 1;
                shares[1][decode] += 1;
            }
            let request = PlaceRequest {
                admits: Some(&none_of_it),
                admits_kept: Some(&cell),
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            assert!(engine.place(&request).is_err(), "list {list}");
        }
        assert_eq!(shares, [[400; 3]; 2], "list {list}");
        assert_eq!(kept(&cell), *word, "list {list}");
    }
}
