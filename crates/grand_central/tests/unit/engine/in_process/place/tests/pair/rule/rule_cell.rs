//! Debug assertions recheck cached lists before deciding and panic on a mismatch, so the tests
//! using `looks` preserve the original answers for the six debug calls per request.

use super::{
    turns::{calls_of, id_at, placed_by, turning},
    *,
};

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

/// Per list, `None` means unasked, `Some(None)` means all accepted, and
/// `Some(Some(n))` counts kept places, including zero.
fn kept(cell: &RuleCell) -> String {
    format!("{cell:?}")
}

fn keeps(prefills: &str, decodes: &str) -> String {
    format!("RuleCell {{ prefills: {prefills}, decodes: {decodes} }}")
}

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

#[test]
fn a_rule_that_turns_under_its_cell_sends_no_pair_to_a_worker_it_refuses_now() {
    let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
    let decodes = [lists.decode_id(0), lists.decode_id(1)];
    let looks = if cfg!(debug_assertions) { 6 } else { 0 };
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

#[test]
fn a_rule_that_turns_from_every_kept_place_is_shed_where_no_cell_places() {
    let (engine, lists, cell) = (turning(), Lists::of(3, 3), RuleCell::new());
    let others = [lists.decode_id(1), lists.decode_id(2)];
    let first = lists.decode_id(0);
    let looks = if cfg!(debug_assertions) { 6 } else { 0 };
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
    asked.set(looks);
    let at = placed_by(engine, &lists, Some(&admits));
    assert_eq!(at[1], 0, "the decode the rule takes now");
}

#[cfg(debug_assertions)]
#[test]
fn a_rule_that_turns_under_its_cell_is_caught_by_a_debug_build() {
    let (engine, heard) = turns::turning_beside_in_order("decode");
    let (lists, cell) = (Lists::of(3, 3), RuleCell::new());
    let decodes = [lists.decode_id(0), lists.decode_id(1)];
    let refused = Cell::new(0);
    let admits = |worker: &dyn Worker| worker_id(worker) != decodes[refused.get()];
    placed_kept(engine, &lists, &admits, &cell);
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

#[test]
fn a_cell_keeps_decode_places_when_marked_kept_for_the_generation() {
    let (engine, lists) = (turning(), Lists::of(3, 4));
    let classes = lists.every();
    let stated: &[u32] = &[0, 2, 3];
    let (excluded_decode, refused_prefill, refused_decode) =
        (lists.decode_id(1), lists.prefill_id(2), lists.decode_id(2));

    let unkept_cell = RuleCell::new();
    let mut pair = lists.under(&classes, &Open);
    pair.decode_places = Some(stated);
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        id != refused_prefill && id != refused_decode
    };
    let req = PlaceRequest {
        admits: Some(&admits),
        admits_kept: Some(&unkept_cell),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let _ = engine.place(&req).expect("unkept placement");
    assert_eq!(kept(&unkept_cell), keeps("None", "None"));

    let cell = RuleCell::new();
    let asked = RefCell::new(Vec::new());
    let tracking = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        id != refused_prefill && id != refused_decode
    };
    let six: Vec<[usize; 2]> = (0..6)
        .map(|_| {
            let req = PlaceRequest {
                admits: Some(&tracking),
                admits_kept: Some(&cell),
                decode_places_kept: true,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
            };
            let placement = engine.place(&req).expect("kept placement");
            let (p, d) = lists.places(&placement);
            [p, d]
        })
        .collect();
    assert_eq!(kept(&cell), keeps("Some(Some(2))", "Some(Some(2))"));
    assert!(
        !asked.borrow().contains(&excluded_decode),
        "excluded decode must never be visited by admits"
    );
    let prefills: Vec<usize> = six.iter().map(|at| at[0]).collect();
    let decodes: Vec<usize> = six.iter().map(|at| at[1]).collect();
    assert!(prefills.iter().all(|&p| p == 0 || p == 1), "{prefills:?}");
    assert!(decodes.iter().all(|&d| d == 0 || d == 3), "{decodes:?}");
    assert_eq!(prefills[0], prefills[2]);
    assert_ne!(prefills[0], prefills[1]);
    assert_eq!(decodes[0], decodes[2]);
    assert_ne!(decodes[0], decodes[1]);
    if !cfg!(debug_assertions) {
        // First request scans 3 prefills + 3 stated decodes, plus 2 picks; later requests check picks only.
        assert_eq!(asked.borrow().len(), 6 + 6 * 2);
    }

    // All stated decodes admitted while one prefill is refused: decode_places must stay intact.
    let cell_all_stated = RuleCell::new();
    let admits_prefills_only = |worker: &dyn Worker| worker_id(worker) != refused_prefill;
    for _ in 0..6 {
        let req = PlaceRequest {
            admits: Some(&admits_prefills_only),
            admits_kept: Some(&cell_all_stated),
            decode_places_kept: true,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        let placement = engine.place(&req).expect("kept placement");
        let (p, d) = lists.places(&placement);
        assert!(p == 0 || p == 1, "prefill {p}");
        assert_ne!(d, 1, "excluded decode 1 must stay excluded");
    }
    assert_eq!(kept(&cell_all_stated), keeps("Some(Some(2))", "Some(None)"));

    // Empty generation-fixed decode_places sheds cleanly without visiting decodes.
    let empty_cell = RuleCell::new();
    let mut empty_pair = lists.under(&classes, &Open);
    empty_pair.decode_places = Some(&[]);
    let empty_req = PlaceRequest {
        admits: Some(&admits_prefills_only),
        admits_kept: Some(&empty_cell),
        decode_places_kept: true,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(empty_pair))
    };
    assert!(engine.place(&empty_req).is_err());
    assert_eq!(kept(&empty_cell), keeps("Some(Some(2))", "Some(None)"));
}

#[test]
fn a_mixed_demand_borrows_the_unchanged_side_from_the_rule_cell() {
    use super::super::super::pair::{kept_held, Ahead};

    let engine = turning();
    let mut lists = Lists::of(4, 4);
    let blind_prefill = Arc::clone(&lists.prefills[0]);
    lists.published[0] = PublishedList::with_facts(Arc::clone(&lists.prefills), move |worker| {
        let mut facts = FixedFacts {
            vision: !Arc::ptr_eq(worker, &blind_prefill),
            ..FixedFacts::default()
        };
        facts.demands.window = 2;
        facts
    });
    let short_decode = Arc::clone(&lists.decodes[3]);
    lists.published[1] = PublishedList::with_facts(Arc::clone(&lists.decodes), move |worker| {
        let mut facts = FixedFacts::default();
        facts.demands.window = if Arc::ptr_eq(worker, &short_decode) {
            1
        } else {
            2
        };
        facts
    });

    let classes = lists.every();
    let stated: &[u32] = &[0, 2, 3];
    let (excluded_decode, refused_prefill, refused_decode) =
        (lists.decode_id(1), lists.prefill_id(3), lists.decode_id(2));
    let mut pair = lists.under(&classes, &Open);
    pair.decode_places = Some(stated);

    let cell = RuleCell::new();
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        id != refused_prefill && id != refused_decode
    };
    let prefill_req = PlaceRequest {
        admits: Some(&admits),
        admits_kept: Some(&cell),
        decode_places_kept: true,
        budget_micros: 10_000_000,
        demands: Demands {
            prefill_vision: true,
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };

    let mut cold_call = Call::default();
    let cold_ahead =
        Ahead::apart(engine.loaded(), &prefill_req, &pair, &mut cold_call).expect("cold ahead");
    assert!(cold_ahead.takes_of_both);
    assert!(cold_call.began.is_some(), "cold cell must start call clock");
    assert_eq!(kept(&cell), keeps("Some(Some(3))", "Some(Some(2))"));

    let mut call = Call::default();
    assert!(
        kept_held(engine.loaded(), &prefill_req, &pair, &mut call).is_none(),
        "blind prefill 0 must route prefill_vision through Ahead::among"
    );
    let mut call = Call::default();
    let ahead = Ahead::apart(engine.loaded(), &prefill_req, &pair, &mut call).expect("ahead");
    assert!(ahead.takes_of_both);
    assert!(call.began.is_none(), "warm cell must not start call clock");
    let held = ahead.held(&pair).expect("held lists");
    assert_eq!(held.prefill_places, Some(&[1_u32, 2][..]));
    assert_eq!(held.decode_places, Some(&[0_u32, 3][..]));
    let cached_decodes = cell
        .decodes
        .get()
        .and_then(|taken| taken.as_deref())
        .expect("cached decode slice");
    assert!(
        ptr::eq(held.decode_places.expect("decode places"), cached_decodes),
        "prefill-only demand must borrow cached decodes without rebuilding"
    );

    let four: Vec<[usize; 2]> = (0..4)
        .map(|_| {
            let placement = engine.place(&prefill_req).expect("warm mixed placement");
            let (p, d) = lists.places(&placement);
            [p, d]
        })
        .collect();
    assert!(four.iter().all(|&[p, _]| p == 1 || p == 2), "{four:?}");
    assert!(four.iter().all(|&[_, d]| d == 0 || d == 3), "{four:?}");
    assert_ne!(four[0][0], four[1][0]);
    assert_ne!(four[0][1], four[1][1]);
    assert!(
        !asked.borrow().contains(&excluded_decode),
        "excluded decode 1 must never be visited by admits"
    );

    let decode_req = PlaceRequest {
        admits: Some(&admits),
        admits_kept: Some(&cell),
        decode_places_kept: true,
        budget_micros: 10_000_000,
        demands: Demands {
            output_window: 2,
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut call = Call::default();
    assert!(kept_held(engine.loaded(), &decode_req, &pair, &mut call).is_none());
    let mut call = Call::default();
    let ahead = Ahead::apart(engine.loaded(), &decode_req, &pair, &mut call).expect("decode ahead");
    assert!(ahead.takes_of_both);
    assert!(call.began.is_none(), "warm cell must not start call clock");
    let held = ahead.held(&pair).expect("decode held");
    assert_eq!(held.prefill_places, Some(&[0_u32, 1, 2][..]));
    assert_eq!(held.decode_places, Some(&[0_u32][..]));
    let cached_prefills = cell
        .prefills
        .get()
        .and_then(|taken| taken.as_deref())
        .expect("cached prefill slice");
    assert!(
        ptr::eq(
            held.prefill_places.expect("prefill places"),
            cached_prefills
        ),
        "decode-only demand must borrow cached prefills without rebuilding"
    );
    for _ in 0..2 {
        let placement = engine.place(&decode_req).expect("decode-demand placement");
        let (p, d) = lists.places(&placement);
        assert!(p <= 2, "prefill {p}");
        assert_eq!(d, 0, "only decode 0 passes rule and output_window");
    }

    let cell_all_stated = RuleCell::new();
    let admits_prefills_only = |worker: &dyn Worker| worker_id(worker) != refused_prefill;
    let all_stated_req = PlaceRequest {
        admits: Some(&admits_prefills_only),
        admits_kept: Some(&cell_all_stated),
        decode_places_kept: true,
        budget_micros: 10_000_000,
        demands: Demands {
            prefill_vision: true,
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut call = Call::default();
    let ahead =
        Ahead::apart(engine.loaded(), &all_stated_req, &pair, &mut call).expect("all stated");
    assert!(call.began.is_some(), "cold cell must start call clock");
    let held = ahead.held(&pair).expect("all stated held");
    assert_eq!(held.prefill_places, Some(&[1_u32, 2][..]));
    assert!(
        ptr::eq(held.decode_places.expect("stated decodes"), stated),
        "when rule accepts all stated decodes, unchanged side must keep stated slice"
    );
}
