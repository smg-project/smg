//! As for singles, admission, rules and picks share one budget in microseconds.
//! For timed calls here, the first ask gets the full budget unless a hold starts timing earlier.
//! Later asks get the remainder. Expiry before a retry overrides even a wait or saturation shed.
//! A hold can skip the budget clock here if the cell already has answers for both lists.
//! `Counted` and `Full` count decisions via one limit check per prefill per decision.

use super::*;

#[derive(Debug)]
struct Slow;

impl PairAdmission for Slow {
    fn has_capacity(&self, _: usize) -> bool {
        thread::sleep(Duration::from_millis(1));
        true
    }

    fn has_room(&self, _: usize) -> bool {
        thread::sleep(Duration::from_millis(1));
        true
    }
}

#[derive(Debug)]
struct Counted(Cell<usize>);

impl PairAdmission for Counted {
    fn has_capacity(&self, _: usize) -> bool {
        self.0.set(self.0.get() + 1);
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

const SPENT: Unplaced = Unplaced::Shed {
    reason: ShedReason::Deadline,
    emptied_by: "budget",
    retry_after_secs: 1,
    side: None,
};

/// `paired_told` omits `healthy`, so the first pick can name an unready prefill.
#[test]
fn a_pairs_later_decision_is_given_what_the_call_has_left_of_the_budget() {
    let (engine, _, budgets) = paired_told(false, DecodePick::default());
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    lists.prefills[0].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest {
        budget_micros: 10_000_000,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Slow)))
    };
    let placement = engine.place(&request).expect("the call's second ask");
    assert_eq!(lists.places(&placement), (1, 0));
    drop(placement);
    let given = std::mem::take(&mut *budgets.lock());
    // Two decisions, each side's pick told its decision's budget.
    assert_eq!(given.len() % 2, 0, "{given:?}");
    let (first, second) = given.split_at(given.len() / 2);
    assert_eq!(first.first(), Some(&10_000_000), "{given:?}");
    // Allow up to 10% elapsed, but at least one 1 ms admission check.
    let left = 9_000_000..=10_000_000 - 1_000;
    assert!(
        !second.is_empty() && second.iter().all(|told| left.contains(told)),
        "the second decision is given what is left: {given:?}"
    );

    let short = PlaceRequest {
        budget_micros: 500,
        ..request
    };
    assert_eq!(engine.place(&short).err(), Some(SPENT));
    let one = budgets.lock().len();
    assert_eq!(one, first.len(), "one decision and no second");
}

/// A zero budget is unlimited. The call skips the budget clock and shows stages `u32::MAX`.
#[test]
fn a_pairs_first_ask_keeps_its_instant_for_a_request_that_states_a_budget() {
    let (engine, _, budgets) = paired_told(false, DecodePick::default());
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let unbounded = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let mut call = Call::default();
    let asked = ask::<false, false>(
        engine.loaded(),
        &unbounded,
        &pair,
        &unbounded.lists,
        &mut call,
    );
    assert!(matches!(asked, Ok(Some(_))), "a placement");
    drop(asked);
    assert!(
        call.began.is_none(),
        "no clock for a request with no budget"
    );
    let given = std::mem::take(&mut *budgets.lock());
    assert!(
        !given.is_empty() && given.iter().all(|told| *told == u32::MAX),
        "no budget is counted: {given:?}"
    );

    let bounded = PlaceRequest {
        budget_micros: 10_000_000,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut call = Call::default();
    let asked = ask::<false, false>(engine.loaded(), &bounded, &pair, &bounded.lists, &mut call);
    assert!(matches!(asked, Ok(Some(_))), "a placement");
    drop(asked);
    assert!(call.began.is_some(), "the first ask's instant is kept");
    let given = std::mem::take(&mut *budgets.lock());
    assert!(
        !given.is_empty() && given.iter().all(|told| *told == 10_000_000),
        "the first decision is given all of it: {given:?}"
    );
}

/// The rule rejects the first pair, so its work falls between decisions.
#[test]
fn a_pairs_decision_behind_its_rule_is_given_what_the_rule_left_of_the_budget() {
    let (engine, _, budgets) = paired_told(false, DecodePick::default());
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let taken = [lists.prefill_id(1), lists.decode_id(1)];
    let slow = |worker: &dyn Worker| {
        thread::sleep(Duration::from_millis(2));
        taken.contains(&worker_id(worker))
    };
    let request = PlaceRequest {
        budget_micros: 10_000_000,
        admits: Some(&slow),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placement = engine.place(&request).expect("the rule's pair");
    assert_eq!(lists.places(&placement), (1, 1));
    drop(placement);
    let given = std::mem::take(&mut *budgets.lock());
    assert_eq!(given.len() % 2, 0, "{given:?}");
    let (first, second) = given.split_at(given.len() / 2);
    assert_eq!(first.first(), Some(&10_000_000), "{given:?}");
    // Use the same 10% margin with a 2 ms minimum for one rule call.
    let left = 9_000_000..=10_000_000 - 2_000;
    assert!(
        !second.is_empty() && second.iter().all(|told| left.contains(told)),
        "the second decision is given what the rule left: {given:?}"
    );

    let short = PlaceRequest {
        budget_micros: 1_000,
        ..request
    };
    assert_eq!(engine.place(&short).err(), Some(SPENT));
    let one = budgets.lock().len();
    assert_eq!(one, first.len(), "one decision and no second");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// With only prefills accepted, expiry skips their saturation check and preserves the rule's shed.
#[test]
fn a_spent_budget_leaves_the_rules_own_shed_where_one_decision_more_was_due() {
    let told = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    for (budget_micros, decisions) in [(10_000_000, 2), (1_000, 1)] {
        let (engine, _) = paired(false);
        let lists = Lists::of(1, 1);
        let classes = lists.every();
        let counted = Counted(Cell::new(0));
        let prefill = lists.prefill_id(0);
        let slow = |worker: &dyn Worker| {
            thread::sleep(Duration::from_millis(2));
            worker_id(worker) == prefill
        };
        let request = PlaceRequest {
            budget_micros,
            admits: Some(&slow),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &counted)))
        };
        assert_eq!(engine.place(&request).err(), Some(told), "{budget_micros}");
        assert_eq!(
            counted.0.get(),
            decisions,
            "{budget_micros}: the decisions made"
        );
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// Neither picker rotates, so the rule may narrow the prefill list after the first saturation shed.
#[test]
fn a_spent_budget_answers_a_pairs_call_as_it_answers_a_single_requests() {
    let (single, _, _) = in_order_budgets(false);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let far = worker_id(list[6].as_ref());
    let slow = |worker: &dyn Worker| {
        thread::sleep(Duration::from_millis(2));
        worker_id(worker) == far
    };
    let request = PlaceRequest {
        budget_micros: 1_000,
        admits: Some(&slow),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let alone = single.place(&request).err();
    assert_eq!(alone, Some(SPENT), "a single request's call");

    let mut document = PolicySpec::pair_presets("random", "random").expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 1);
    let classes = lists.every();
    for prefill in &lists.prefills[..] {
        prefill.set_overloaded(true);
    }
    let taken = [lists.prefill_id(0), lists.decode_id(0)];
    let asked = Cell::new(0);
    let slow = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        thread::sleep(Duration::from_millis(2));
        taken.contains(&worker_id(worker))
    };
    let request = PlaceRequest {
        budget_micros: 1_000,
        admits: Some(&slow),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let paired = engine.place(&request).err();
    assert_eq!(paired, alone, "the two calls answer alike");
    assert_eq!(asked.get(), 3, "the rule was asked of both lists");

    let roomy = PlaceRequest {
        budget_micros: 10_000_000,
        ..request
    };
    assert_eq!(rows::shed_of(engine.place(&roomy)), rows::SATURATED);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Here both pickers rotate, so the hold checks the rule before the first decision.
#[test]
fn a_pairs_hold_ahead_spends_the_requests_budget() {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let refused = lists.prefill_id(0);
    let asked = Cell::new(0);
    let slow = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        thread::sleep(Duration::from_millis(2));
        worker_id(worker) != refused
    };
    let counted = Counted(Cell::new(0));
    let request = PlaceRequest {
        budget_micros: 1_000,
        admits: Some(&slow),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &counted)))
    };
    assert_eq!(engine.place(&request).err(), Some(SPENT));
    assert_eq!(asked.get(), 4, "the rule was asked of each worker once");
    assert_eq!(counted.0.get(), 0, "no decision was made");

    let roomy = PlaceRequest {
        budget_micros: 10_000_000,
        ..request
    };
    let placement = engine.place(&roomy).expect("the rule's pair");
    assert_eq!(lists.places(&placement).0, 1, "the prefill the rule takes");
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Even if filling the cell exhausts the budget, reusing both answers leaves the next budget whole.
#[test]
fn a_request_that_fills_its_cell_spends_its_budget_on_the_rules_asks() {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let refused = lists.prefill_id(0);
    let slow = |worker: &dyn Worker| {
        thread::sleep(Duration::from_millis(2));
        worker_id(worker) != refused
    };
    let counted = Counted(Cell::new(0));
    let cell = RuleCell::new();
    let request = PlaceRequest {
        budget_micros: 1_000,
        admits: Some(&slow),
        admits_kept: Some(&cell),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &counted)))
    };
    assert_eq!(engine.place(&request).err(), Some(SPENT));
    assert_eq!(counted.0.get(), 0, "no decision was made");
    assert_eq!(
        format!("{cell:?}"),
        "RuleCell { prefills: Some(Some(1)), decodes: Some(None) }",
        "the cell keeps the rule's word of both lists"
    );

    let placement = engine.place(&request).expect("the rule's pair");
    assert_eq!(lists.places(&placement).0, 1, "the prefill the rule takes");
    drop(placement);
    assert_ne!(counted.0.get(), 0, "a decision was made");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Once held to the rule's workers, a wait needs neither a second rule check nor another decision.
#[test]
fn a_call_held_to_its_rules_workers_counts_the_hold_and_answers_its_wait() {
    for (budget_micros, answer, decisions) in
        [(10_000_000, Unplaced::PrefillsFull, 1), (1_000, SPENT, 0)]
    {
        let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
        document.generation = 1;
        let engine = hosted(engine_of(&document));
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        let plain = Full(Cell::new(0));
        let unruled = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &plain)));
        assert_eq!(engine.place(&unruled).err(), Some(Unplaced::PrefillsFull));
        let one = plain.0.get();
        assert!(one > 0, "a decision reads the prefills' limits");
        let refused = lists.prefill_id(0);
        let asked = Cell::new(0);
        let slow = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            thread::sleep(Duration::from_millis(2));
            worker_id(worker) != refused
        };
        let full = Full(Cell::new(0));
        let request = PlaceRequest {
            budget_micros,
            admits: Some(&slow),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &full)))
        };
        assert_eq!(
            engine.place(&request).err(),
            Some(answer),
            "{budget_micros}"
        );
        assert_eq!(
            asked.get(),
            4,
            "{budget_micros}: the rule was asked of each worker once"
        );
        assert_eq!(
            full.0.get(),
            decisions * one,
            "{budget_micros}: the decisions made, by the limits they read"
        );
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

#[derive(Debug)]
struct Full(Cell<usize>);

impl PairAdmission for Full {
    fn has_capacity(&self, _: usize) -> bool {
        self.0.set(self.0.get() + 1);
        false
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// Without a prior hold, the first wait here triggers a rule check on both lists.
#[test]
fn a_spent_budget_answers_behind_a_first_decisions_wait_once_its_rule_was_asked() {
    for (budget_micros, answer, decisions) in
        [(10_000_000, Unplaced::PrefillsFull, 2), (1_000, SPENT, 1)]
    {
        let (engine, _) = paired(false);
        let lists = Lists::of(1, 1);
        let classes = lists.every();
        let full = Full(Cell::new(0));
        let asked = Cell::new(0);
        let slow = |_: &dyn Worker| {
            asked.set(asked.get() + 1);
            thread::sleep(Duration::from_millis(2));
            true
        };
        let request = PlaceRequest {
            budget_micros,
            admits: Some(&slow),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &full)))
        };
        assert_eq!(
            engine.place(&request).err(),
            Some(answer),
            "{budget_micros}"
        );
        assert_eq!(asked.get(), 2, "{budget_micros}: the rule's calls");
        assert_eq!(
            full.0.get(),
            decisions,
            "{budget_micros}: the decisions made"
        );
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// Rejecting all prefills leaves decodes unchecked, so a later hold may still need the rule.
#[test]
fn a_demanding_pair_that_reads_a_standing_cell_reads_no_clock_at_its_hold() {
    use super::super::super::pair::Ahead;

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let refused = lists.prefill_id(0);
    let rule = |worker: &dyn Worker| worker_id(worker) != refused;
    let cell = RuleCell::new();
    let pair = lists.under(&classes, &Open);
    let filling = PlaceRequest {
        budget_micros: 10_000_000,
        admits: Some(&rule),
        admits_kept: Some(&cell),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine.place(&filling).expect("the rule's pair");
    assert_eq!(lists.places(&placement).0, 1, "the prefill the rule takes");
    drop(placement);

    let demanding = PlaceRequest {
        demands: Demands {
            input_window: 1_024,
            ..Demands::default()
        },
        ..filling
    };
    let mut call = Call::default();
    let held = Ahead::apart(engine.loaded(), &demanding, &pair, &mut call);
    assert!(held.is_ok_and(|held| held.takes_of_both), "the cell's word");
    assert!(call.began.is_none(), "a word that stands: no clock is read");

    let unlent = PlaceRequest {
        admits_kept: None,
        made: Default::default(),
        ..demanding
    };
    let mut call = Call::default();
    let held = Ahead::apart(engine.loaded(), &unlent, &pair, &mut call);
    assert!(held.is_ok_and(|held| held.takes_of_both), "the rule's word");
    assert!(call.began.is_some(), "the rule is asked: the count starts");

    let fresh = RuleCell::new();
    let first = PlaceRequest {
        admits_kept: Some(&fresh),
        made: Default::default(),
        ..demanding
    };
    let mut call = Call::default();
    let held = Ahead::apart(engine.loaded(), &first, &pair, &mut call);
    assert!(
        held.is_ok_and(|held| held.takes_of_both),
        "the word it keeps"
    );
    assert!(call.began.is_some(), "no word yet: the count starts");

    let nobody = |_: &dyn Worker| false;
    let half = RuleCell::new();
    let alone = PlaceRequest {
        admits: Some(&nobody),
        admits_kept: Some(&half),
        made: Default::default(),
        ..demanding
    };
    for _ in 0..2 {
        let mut call = Call::default();
        let held = Ahead::apart(engine.loaded(), &alone, &pair, &mut call);
        assert!(held.is_ok_and(|held| held.nobody), "no prefill is taken");
        let kept = (half.prefills.get().is_some(), half.decodes.get().is_some());
        assert_eq!(kept, (true, false), "the prefills' word alone");
        assert!(call.began.is_some(), "one word of two: the count starts");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// For a pair's own hard demand, `kept_held` needs whole lists and proof every worker qualifies.
#[test]
fn a_demand_every_worker_meets_is_held_as_a_request_that_states_none() {
    use super::super::super::pair::{kept_held, Ahead};

    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let refused = lists.prefill_id(0);
    let asked = Cell::new(0);
    let rule = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != refused
    };
    let cell = RuleCell::new();
    let pair = lists.under(&classes, &Open);
    let met = Demands {
        input_window: 1_024,
        ..Demands::default()
    };
    let demanding = PlaceRequest {
        budget_micros: 10_000_000,
        admits: Some(&rule),
        admits_kept: Some(&cell),
        demands: met,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut call = Call::default();
    // Missing records or a failed demand leave filtering to the hold. In either case,
    // `kept_held` neither builds the records nor starts the budget clock.
    let sent_on = kept_held(engine.loaded(), &demanding, &pair, &mut call).is_none();
    assert!(sent_on, "no decision has read the lists");
    let made = engine.loaded().members_kept(pair.prefill).is_some();
    assert!(!made, "the test makes no list's records");
    let placement = engine.place(&demanding).expect("the rule's pair");
    assert_eq!(lists.places(&placement).0, 1, "the prefill the rule takes");
    drop(placement);

    let mut call = Call::default();
    let kept = kept_held(engine.loaded(), &demanding, &pair, &mut call).expect("the cell is read");
    let places = kept.held.and_then(|held| held.prefill_places);
    assert_eq!(places, Some(&[1_u32][..]), "the rule's prefill");
    assert!(kept.takes_of_both, "the cell's word");
    assert!(call.began.is_none(), "a word that stands: no clock is read");

    let unlent = PlaceRequest {
        admits_kept: None,
        made: Default::default(),
        ..demanding
    };
    asked.set(0);
    let mut call = Call::default();
    let held = Ahead::of(engine.loaded(), &unlent, &pair, &mut call);
    assert!(held.is_ok_and(|held| held.takes_of_both), "the rule's word");
    assert_eq!(asked.get(), 4, "the rule was asked of each worker once");
    assert!(call.began.is_some(), "the rule is asked: the count starts");

    let fresh = RuleCell::new();
    let first = PlaceRequest {
        admits_kept: Some(&fresh),
        made: Default::default(),
        ..demanding
    };
    let mut call = Call::default();
    let kept = kept_held(engine.loaded(), &first, &pair, &mut call).expect("the cell is read");
    assert!(kept.takes_of_both, "the word it keeps");
    assert!(call.began.is_some(), "no word yet: the count starts");

    let nobody = |_: &dyn Worker| false;
    let half = RuleCell::new();
    let alone = PlaceRequest {
        admits: Some(&nobody),
        admits_kept: Some(&half),
        made: Default::default(),
        ..demanding
    };
    for _ in 0..2 {
        let mut call = Call::default();
        let kept = kept_held(engine.loaded(), &alone, &pair, &mut call).expect("the cell is read");
        assert!(kept.nobody, "no prefill is taken");
        let words = (half.prefills.get().is_some(), half.decodes.get().is_some());
        assert_eq!(words, (true, false), "the prefills' word alone");
        assert!(call.began.is_some(), "one word of two: the count starts");
    }

    let failing = PlaceRequest {
        demands: Demands { decoding: 3, ..met },
        made: Default::default(),
        ..demanding
    };
    let mut call = Call::default();
    let sent_on = kept_held(engine.loaded(), &failing, &pair, &mut call).is_none();
    assert!(sent_on, "no decode states that way: the hold's to cut");
    assert!(call.began.is_none(), "the reader read no clock");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
