//! The budget a pair's call counts across its asks. A single request's
//! call gives its first decision the request's whole budget and each later
//! one what the call has left of it, and it sheds a request none of whose
//! budget is left (the admission cases hold it). A pair's call asks again
//! as a single request's does, and counts its request's one budget so.

use super::*;

/// A pair's host that admits every worker and takes a millisecond over
/// each answer: the time a decision of its pair takes is the request's.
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

/// A pair's host that admits every worker and counts its answers of a
/// prefill's limit: a decision reads each prefill's limit once.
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

/// The shed of a request none of whose budget is left: under `budget`, and
/// on no side of a pair.
const SPENT: Unplaced = Unplaced::Shed {
    reason: ShedReason::Deadline,
    emptied_by: "budget",
    retry_after_secs: 1,
    side: None,
};

/// A pair's call gives its first decision the request's whole budget, and
/// a later one what the call has left of it. Over two prefills the first
/// of which cannot be sent to, the call decides twice: the first decision
/// names that prefill, the second the other. The host's admission takes a
/// millisecond over each answer, so the second decision is given less than
/// the first by that at least. A request none of whose budget is left
/// behind its first decision is shed under `budget`, with no further
/// decision, as a single request is.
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
    // Less by one answer of the admission at least, and not a tenth of the
    // budget gone: what is left of it, and no other number.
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

/// The count starts at the call's first ask where no hold stands ahead of
/// it: a pair that states a budget has that ask's instant kept. A pair
/// that states no budget reads no clock for one: its ask counts none, and
/// its call keeps no instant.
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
    // A stage is shown the widest value where its request states none.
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

/// The time a rule takes between two asks is the request's. The one pair
/// the rule takes stands last in both lists, and the rule takes two
/// milliseconds a worker. The first decision names workers it refuses, the
/// rule is asked of the two lists, and the second decision, held to the
/// rule's pair, is given what the call has left: less by the rule's calls.
/// Under a budget of one millisecond the call makes no second decision:
/// the request is shed under `budget`, on no side.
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
    // Less by one call of the rule at least, and not a tenth of the budget
    // gone.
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

/// Where the rule takes a prefill and no decode, one decision more is held
/// to the rule's prefills alone, and the call answers the rule's own shed
/// where that decision sheds nothing. A call none of whose budget is left
/// makes no such decision: it answers the rule's shed all the same, since
/// the rule's word of the lists is true whatever the clock reads. The
/// host's admission counts the decisions: each reads the one prefill's
/// limit once.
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

/// A call none of whose budget is left when its next ask is due answers
/// the budget's shed, whatever its request's kind and whatever its first
/// decision answered. A single request's first decision names workers its
/// rule refuses. A pair's sheds the request as saturated over its
/// prefills, which a rule may narrow, so the rule is asked: its pickers
/// take no turns, so no hold stands ahead of that decision. The rule takes
/// two milliseconds a worker and the budget is one: both calls answer the
/// same shed, under `budget` and on no side, and the pair's shed as
/// saturated does not stand in its place. Under a budget the rule does not
/// spend, the pair's second decision is made among the rule's workers, and
/// sheds the request as saturated.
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
    // Both prefills are over their thresholds. The rule takes the first,
    // and the one decode.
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

/// The hold of a picker that takes turns spends the request's budget, as
/// a single request's hold does. Both pickers of the pair take turns. The
/// rule takes two milliseconds a worker and refuses the first prefill, so
/// it is asked of the two lists ahead of the call's first decision, and
/// the count of the budget starts ahead of it. Under a budget of one
/// millisecond the call makes no decision: the request is shed under
/// `budget`, on no side, and the host's admission is asked of no prefill.
/// Under a budget the rule does not spend, the first decision is made
/// among the rule's workers.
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

/// The request that fills a cell spends its budget on the rule's asks, as
/// the hold of one that lends none does, and one that reads the cell
/// spends none of it ahead of its first decision. Both pickers of the
/// pair take turns. The rule takes two milliseconds a worker and refuses
/// the first prefill. Under a budget of one millisecond the first request
/// that lends the cell asks the rule of the two lists, and the count of
/// its budget starts ahead of them: it is shed under `budget`, on no
/// side, with no decision made, and the cell keeps the rule's word. A
/// second request of the same budget reads the cell and spends none of
/// it ahead: its first decision is given the whole budget, and it is
/// placed on the prefill the rule takes.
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

/// A call held ahead to its rule's workers counts its budget from the
/// hold on, and answers its first decision's wait as it is. Both pickers
/// of the pair take turns. The rule refuses the first prefill and takes a
/// worker of each list: it is asked of the two lists ahead of the call's
/// first decision, and the call is marked held to its workers. The one
/// prefill it takes stands at its host's admission limit. Under a budget
/// the rule does not spend, the first decision says the wait and the wait
/// answers the call: the rule is asked no second time, and no second
/// decision is made. Under a budget of one millisecond the hold spends it:
/// the request is shed under `budget`, and no decision is made. The host's
/// admission counts the decisions by the limits they read: a request with
/// no rule, which one decision answers the wait, says how many one reads.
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
        // What one decision reads of the host's admission.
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

/// A pair's host whose prefills stand at their admission limit, and that
/// counts its answers of that limit: a decision reads each prefill's once.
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

/// A call none of whose budget is left does not wait for a prefill's room.
/// The one prefill stands at its host's admission limit: the call's first
/// decision says the wait, and the rule the request states is asked of the
/// two lists before the call waits. It takes both workers, and two
/// milliseconds over each. Under a budget it does not spend, the decision
/// among the rule's workers says the wait again. Under a budget of one
/// millisecond that decision is not made: the request is shed under
/// `budget`, on no side. The host's admission counts the decisions.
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

/// A pair's own request that states a hard demand and reads a cell whose
/// word stands reads no clock at its hold, as one that states no demand
/// reads none: the count of its budget starts at its first ask. Both
/// pickers of the pair take turns, and the rule refuses the first
/// prefill. A first request fills the cell. A second states an input
/// window, which every worker meets: its hold reads the cell's word and
/// asks the rule of no list, so its call keeps no instant. With no cell
/// lent the same request's hold asks the rule, and the count starts ahead
/// of it. So it does over a cell that holds no word yet, and over one
/// that keeps the prefills' word alone: a rule that takes no prefill
/// leaves the decodes unasked, and a later call may ask them.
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

/// A pair's own request whose hard demand every worker of both lists
/// meets is held as one that states none, once the lists' records stand:
/// where it lends a cell its hold reads the cell, and cuts no word of it.
/// Both pickers of the pair take turns, and the rule refuses the first
/// prefill. The request states an input window, which every worker meets.
///
/// Over lists no decision has read, the cell's reader sends the request
/// on: the test of the lists' entries makes no list's records, and the
/// hold walks the lists as before. That first call fills the cell, and
/// its decision makes the records. From then on the reader answers the
/// hold with the rule's places, and the call keeps no instant. With no
/// cell lent the hold asks the rule of each worker once, and the count of
/// the budget starts ahead of it.
///
/// The count starts as at the hold that cuts a cell's word. Over a cell
/// that holds no word yet the request fills it, and the count starts
/// ahead of the rule's asks. Over one that keeps the prefills' word alone
/// it starts at each such request: a rule that takes no prefill leaves
/// the decodes unasked.
///
/// A demand that a decode fails is not read so: the reader sends that
/// request on with no clock read, and the hold cuts the cell's word by
/// the workers that meet the demand.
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
