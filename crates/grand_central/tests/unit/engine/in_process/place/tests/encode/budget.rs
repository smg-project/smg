//! One budget covers the whole call, as for pairs and single requests. When timing starts
//! at the first ask, that decision gets the full budget. Later asks get the remainder even
//! if only an encoder failed. An ask with no time left sheds under `budget` without naming
//! a side or making another decision.

use super::*;

/// The picker's millisecond counts against the request, making the next decision's
/// smaller budget observable.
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

/// Budgets are in microseconds, in prefill pick order.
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

const SPENT: Unplaced = Unplaced::Shed {
    reason: ShedReason::Deadline,
    emptied_by: "budget",
    retry_after_secs: 1,
    side: None,
};

/// Split the picks evenly between the two decisions in these cases. Allow up to 10% of
/// ten seconds to elapse, but require at least the first pick's millisecond. Return the
/// number of picks per decision.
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

#[test]
fn an_ask_behind_one_given_up_for_an_encoder_alone_is_given_what_the_call_has_left() {
    let (engine, budgets) = noting();
    let three = Three::of([1, 1, 2], |_, _| false);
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

    // Separate the asks to distinguish an encoder miss from the subsequent deadline refusal.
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

    assert_eq!(engine.place(&short).err(), Some(SPENT));
    let one = budgets.lock().len();
    assert_eq!(one, first, "one decision and no second");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Without a budget the call reads no clock for it and stages see `u32::MAX`.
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

/// Here the route rule runs on both workers after the initial wait decision. If it spends
/// the remaining budget, the call must shed before waiting on `PrefillsFull`.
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
