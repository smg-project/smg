//! The budget an encode request's call counts across its asks: one budget
//! a call, as a pair's call and a single request's count it. Each ask of
//! the call is given what the call has left, whatever kept the ask before
//! it from a placement: a side of the pair, or an item's encoder alone.

use super::*;

/// A picker of the prefill side that names every prefill the filters keep,
/// in the list's order, notes the budget its decision was given, and takes
/// a millisecond over it: the time a decision takes is the request's.
#[derive(Debug)]
struct Noting(Budgets);

impl Lifecycle for Noting {}

impl Picker for Noting {
    fn name(&self) -> &'static str {
        "noting"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        self.0.lock().push(facts.budget_micros);
        thread::sleep(Duration::from_millis(1));
        push_drawn(candidates, kept, out);
    }
}

/// [`keeping`] with [`Noting`] as the pick of its prefill side, and the
/// budget each decision's prefill pick was given, in order.
fn noting() -> (&'static InProcess, Budgets) {
    let budgets = Budgets::default();
    let noted = Arc::clone(&budgets);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("noting", move || Box::new(Noting(Arc::clone(&noted))));
    added.expect("a free name");
    let mut document = keeping();
    document.generation = 1;
    let prefill = document.profiles.get_mut("prefill");
    prefill.expect("the prefill profile").pick = "noting".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (hosted(engine), budgets)
}

/// The shed of a request none of whose budget is left: under `budget`, and
/// on no side of the pair.
const SPENT: Unplaced = Unplaced::Shed {
    reason: ShedReason::Deadline,
    emptied_by: "budget",
    retry_after_secs: 1,
    side: None,
};

/// What the picks of two decisions were given, as `given` lists them: the
/// first decision's all of the budget, the second's what the call had left
/// of it. Less by the millisecond the first pick took at least, and not a
/// tenth of the budget gone: what is left, and no other number. Answers
/// the picks of one decision.
fn one_decisions(given: &[u32]) -> usize {
    assert_eq!(given.len() % 2, 0, "two decisions: {given:?}");
    let (first, second) = given.split_at(given.len() / 2);
    assert!(
        !first.is_empty() && first.iter().all(|told| *told == 10_000_000),
        "the first decision is given all of it: {given:?}"
    );
    let left = 9_000_000..=10_000_000 - 1_000;
    assert!(
        second.iter().all(|told| left.contains(told)),
        "the second decision is given what is left: {given:?}"
    );
    first.len()
}

/// An encode request's call gives its first decision the request's whole
/// budget, and a later one what the call has left of it, as a pair's call
/// does. Over two prefills the first of which cannot be sent to, the call
/// decides twice: the first decision names that prefill, the second the
/// other. A request none of whose budget is left behind its first decision
/// is shed under `budget`, on no side, with no further decision.
#[test]
fn an_encode_requests_later_decision_is_given_what_the_call_has_left_of_the_budget() {
    let (engine, budgets) = noting();
    let three = Three::of([2, 1, 1], |_, _| false);
    trip(&three.workers[0][0]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        budget_micros: 10_000_000,
        ..asking(three.lists((&[PLAIN], &[1, 1])), items)
    };
    let placement = engine.place(&request).expect("the call's second ask");
    assert_eq!(three.places(&placement), (1, 0, vec![0]));
    drop(placement);
    let given = std::mem::take(&mut *budgets.lock());
    let first = one_decisions(&given);

    let short = PlaceRequest {
        budget_micros: 500,
        ..request
    };
    assert_eq!(engine.place(&short).err(), Some(SPENT));
    let one = budgets.lock().len();
    assert_eq!(one, first, "one decision and no second");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// An ask given up for an encoder alone is an ask of the same call: the
/// ask behind it is given what the call has left. The pair's two workers
/// can be sent to, and the encoder the first decision names cannot. The
/// second decision leaves that encoder out, and is given less than the
/// first. Under a budget the first decision spends, the call's next ask
/// makes no decision: it answers the budget's shed, on no side.
#[test]
fn an_ask_behind_one_given_up_for_an_encoder_alone_is_given_what_the_call_has_left() {
    let (engine, budgets) = noting();
    let three = Three::of([1, 1, 2], |_, _| false);
    // The first encoder holds fewer requests, and its breaker is open.
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let lists = three.lists((&[PLAIN; 2], &[1]));
    let request = PlaceRequest {
        budget_micros: 10_000_000,
        ..asking(lists, items)
    };
    let placement = engine.place(&request).expect("the call's second ask");
    assert_eq!(three.places(&placement), (0, 0, vec![1]));
    drop(placement);
    let given = std::mem::take(&mut *budgets.lock());
    let first = one_decisions(&given);

    // The two asks of one call, by hand: the first is given up for the
    // encoder alone, and the second is refused by the count.
    let short = PlaceRequest {
        budget_micros: 500,
        ..asking(lists, items)
    };
    let mut call = Call::default();
    let asked = ask::<false, false>(
        engine.loaded(),
        &short,
        &lists,
        items,
        &short.lists,
        &mut call,
    );
    assert!(matches!(asked, Ok(None)), "no placement");
    assert!(call.past_encoder, "given up for the encoder alone");
    assert_eq!(call.missed, [three.id(2, 0)]);
    let asked = ask::<false, false>(
        engine.loaded(),
        &short,
        &lists,
        items,
        &short.lists,
        &mut call,
    );
    assert_eq!(asked.err(), Some(SPENT), "the next ask of the same call");
    let one = std::mem::take(&mut *budgets.lock()).len();
    assert_eq!(one, first, "one decision and no second");

    // The call whole answers the same shed.
    assert_eq!(engine.place(&short).err(), Some(SPENT));
    let one = budgets.lock().len();
    assert_eq!(one, first, "one decision and no second");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The count starts at the call's first ask: an encode request that states
/// a budget has that ask's instant kept. One that states no budget reads
/// no clock for one: its ask counts none, and its call keeps no instant.
#[test]
fn an_encode_requests_first_ask_keeps_its_instant_for_a_request_that_states_a_budget() {
    let (engine, budgets) = noting();
    let three = Three::of([1, 1, 1], |_, _| false);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let lists = three.lists((&[PLAIN], &[1]));
    let unbounded = asking(lists, items);
    let mut call = Call::default();
    let asked = ask::<false, false>(
        engine.loaded(),
        &unbounded,
        &lists,
        items,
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
        ..asking(lists, items)
    };
    let mut call = Call::default();
    let asked = ask::<false, false>(
        engine.loaded(),
        &bounded,
        &lists,
        items,
        &bounded.lists,
        &mut call,
    );
    assert!(matches!(asked, Ok(Some(_))), "a placement");
    drop(asked);
    assert!(call.began.is_some(), "the first ask's instant is kept");
    let given = std::mem::take(&mut *budgets.lock());
    assert!(
        !given.is_empty() && given.iter().all(|told| *told == 10_000_000),
        "the first decision is given all of it: {given:?}"
    );
}

/// An encode request's call does not wait where none of its budget is
/// left, as a pair's does not. Its one prefill stands at its host's
/// admission limit: the first decision says the wait, and the rule is
/// asked of the pair's two workers, two milliseconds each, before the call
/// waits. Under a budget the rule does not spend, the decision among its
/// workers says the wait again. Under a budget of one millisecond the
/// request is shed under `budget`, on no side.
#[test]
fn a_spent_budget_answers_behind_an_encode_requests_wait_once_its_rule_was_asked() {
    let engine = hearing(fewest(DecodePick::default())).0;
    let three = Three::of([1, 1, 1], |_, _| false);
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let full = Capacity(|_| false);
    let mut lists = three.lists((&[PLAIN], &[1]));
    lists.pair.admission = &full;
    let asked = Cell::new(0);
    let slow = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        thread::sleep(Duration::from_millis(2));
        true
    };
    for (budget_micros, answer) in [(10_000_000, Unplaced::PrefillsFull), (1_000, SPENT)] {
        let request = PlaceRequest {
            budget_micros,
            admits: Some(&slow),
            ..asking(lists, items)
        };
        assert_eq!(
            engine.place(&request).err(),
            Some(answer),
            "{budget_micros}"
        );
        assert_eq!(asked.take(), 2, "{budget_micros}: the rule's calls");
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
