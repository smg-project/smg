//! When none of the first decision's targets can be used, `hold_to_rule` restricts
//! later decisions to workers the route accepts. After a miss, the call checks each
//! list against the rule at most once. It releases both sides of a failed pick before
//! checking the lists, so a panic there cannot strand a lease.
//!
//! The classic gateway filters before selection for both pairs and single requests.
//! It counts available workers that pass the rule. See `rows` for which first
//! saturation sheds survive filtering and `waits` for the order of capacity checks.

use super::*;

fn both_given_up(prefill: WorkerId, decode: WorkerId) -> [(String, WorkerId); 4] {
    [
        ("issued at 0".to_owned(), prefill),
        ("issued at 0".to_owned(), decode),
        ("released CommitFailed".to_owned(), prefill),
        ("released CommitFailed".to_owned(), decode),
    ]
}

fn both_issued(prefill: WorkerId, decode: WorkerId) -> [(String, WorkerId); 2] {
    [
        ("issued at 0".to_owned(), prefill),
        ("issued at 0".to_owned(), decode),
    ]
}

/// Three decisions on whole lists reach only three prefills and twelve decodes here.
#[test]
fn the_one_pair_a_rule_takes_in_two_long_lists_is_found_by_the_second_decision() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(13, 13);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let (prefill, decode) = (lists.prefill_id(12), lists.decode_id(12));
    let calls = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        let id = worker_id(worker);
        id == prefill || id == decode
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (12, 12), "the rule's one pair");
    assert_eq!(
        calls.get(),
        2 * MAX_TARGETS + 26 + 2,
        "each target's two sides, the two lists, the pick's two sides"
    );
    let first = both_given_up(lists.prefill_id(0), lists.decode_id(0));
    assert_eq!(
        said(&heard),
        [&first[..], &both_issued(prefill, decode)].concat(),
        "two decisions"
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Excluding the prefill below threshold leaves only an overloaded prefill.
/// This binding and the classic gateway both allow fallback here.
#[test]
fn a_pair_is_placed_on_the_rules_prefill_though_it_is_overloaded() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(2, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    lists.prefills[1].set_overloaded(true);
    let (refused, decode) = (lists.prefill_id(0), lists.decode_id(0));
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine.place(&request).expect("the binding's fallback");
    assert_eq!(lists.places(&placement), (1, 0), "the overloaded prefill");
    let taken = both_issued(lists.prefill_id(1), decode);
    assert_eq!(
        said(&heard),
        [&both_given_up(refused, decode)[..], &taken].concat(),
        "two decisions"
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// As in the classic gateway, skip tried prefills only while another accepted one is open.
#[test]
fn a_pair_is_placed_on_the_rules_prefill_though_an_earlier_attempt_tried_it() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(2, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let (refused, decode) = (lists.prefill_id(0), lists.decode_id(0));
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let tried = [lists.prefill_id(1)];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine
        .place(&retry)
        .expect("tried, and the rule's one prefill");
    assert_eq!(lists.places(&placement), (1, 0), "the tried prefill");
    let taken = both_issued(lists.prefill_id(1), decode);
    assert_eq!(
        said(&heard),
        [&both_given_up(refused, decode)[..], &taken].concat(),
        "two decisions"
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// With no accepted decode, the extra decision gets just the accepted prefills.
/// Its shed leaves the rule's answer intact here.
#[test]
fn a_pair_whose_rule_takes_no_worker_of_a_list_is_shed_under_its_name() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(3, 2);
    lists.decodes[1].set_status(WorkerStatus::NotReady);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let prefills = [0, 1, 2].map(|at| lists.prefill_id(at));
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        prefills.contains(&id)
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    let (first, decodes) = (prefills[0], [0, 1].map(|at| lists.decode_id(at)));
    // The unready decode is checked on the list but skipped when checking picks.
    let picks = [first, decodes[0], first];
    assert_eq!(
        *asked.borrow(),
        [&picks[..], &prefills, &decodes].concat(),
        "the picks, the prefills, the decodes"
    );
    let given_up = both_given_up(first, decodes[0]);
    assert_eq!(said(&heard), given_up, "one decision that picked");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// One limit read per decision on a single prefill lets the test fault the second decision.
#[derive(Debug)]
struct FailsBehind(Cell<usize>);

impl PairAdmission for FailsBehind {
    fn has_capacity(&self, _: usize) -> bool {
        let left = self.0.get();
        assert!(left > 0, "the caller's admission failed");
        self.0.set(left - 1);
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// A fault in the extra decision overrides the rule's shed.
#[test]
fn a_decision_more_that_panics_is_the_calls_refusal() {
    let (engine, _) = paired(false);
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let failing = FailsBehind(Cell::new(1));
    let pair = lists.under(&classes, &failing);
    let (prefill, decode) = (lists.prefill_id(0), lists.decode_id(0));
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        id == prefill
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    assert_eq!(
        engine.place(&request).err(),
        Some(Unplaced::Refused(DecisionRefused::Faulted))
    );
    let asked = asked.borrow();
    assert!(asked.ends_with(&[prefill, decode]), "both lists: {asked:?}");
    assert_eq!(engine.faults(), 1);
}

/// With an accepted worker on each side, the decision owns the partner check.
#[test]
fn a_rule_whose_workers_do_not_pair_is_answered_by_the_decision() {
    let (engine, _) = paired(false);
    let lists = Lists::of(2, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..], &[1][..]]);
    let pair = lists.under(&classes, &Open);
    let (prefill, decode) = (lists.prefill_id(0), lists.decode_id(1));
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        id == prefill || id == decode
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = engine.place(&request).err()
    else {
        panic!("a shed");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "partnered"));
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Without a health filter, three unready prefills could exhaust the attempts.
/// The first decision triggers list checks even though the rule refused no pick.
#[test]
fn a_pair_whose_first_picks_are_not_ready_is_held_to_the_rules_workers() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(6, 1);
    for prefill in &lists.prefills[..3] {
        prefill.set_status(WorkerStatus::NotReady);
    }
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let (last, decode) = (lists.prefill_id(5), lists.decode_id(0));
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        id == last || id == decode
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine.place(&request).expect("the call's second decision");
    assert_eq!(lists.places(&placement), (5, 0));
    let given_up = both_given_up(lists.prefill_id(0), decode).to_vec();
    assert_eq!(
        said(&heard),
        [given_up, both_issued(last, decode).to_vec()].concat(),
        "two decisions"
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_held_pair_whose_prefills_are_at_their_limit_answers_the_word_its_caller_waits_on() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(2, 1);
    let classes = lists.every();
    let gates = Gates(|prefill| prefill != 1, |_| true);
    let pair = lists.under(&classes, &gates);
    let (refused, decode) = (lists.prefill_id(0), lists.decode_id(0));
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    assert_eq!(engine.place(&request).err(), Some(Unplaced::PrefillsFull));
    assert_eq!(
        said(&heard),
        both_given_up(refused, decode),
        "one decision issued"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// With shedding enabled, the only accepted decode is overloaded. As in the gateway,
/// this leaves no open partner to justify waiting for prefill capacity.
#[test]
fn a_held_pair_whose_decode_is_overloaded_is_shed_ahead_of_its_prefills_limit() {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let gates = Gates(|prefill| prefill != 1, |_| true);
    lists.decodes[1].set_overloaded(true);
    let pair = lists.under(&classes, &gates);
    let taken = [lists.prefill_id(1), lists.decode_id(1)];
    let admits = |worker: &dyn Worker| taken.contains(&worker_id(worker));
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let answer = engine.place(&request).err();
    let saturated = matches!(
        answer,
        Some(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    );
    assert!(saturated, "{answer:?}");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// When recording a prompt's destination, the decision checks targets itself.
/// The walk reuses those answers, including refusals that constrain later decisions.
#[test]
fn a_pair_whose_decision_asks_the_rule_itself_is_held_to_the_rules_workers() {
    let mut document = PolicySpec::pair_presets("cache_aware", "cache_aware").expect("presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(13, 13);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let tokens: Vec<u32> = (1_000..5_096).collect();
    let taken = [lists.prefill_id(12), lists.decode_id(12)];
    let admits = |worker: &dyn Worker| taken.contains(&worker_id(worker));
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (12, 12), "the rule's one pair");
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Ask only about workers at the caller's places. An out-of-range place names no worker.
#[test]
fn the_rule_is_asked_among_the_places_a_pairs_caller_states() {
    let (engine, _) = paired(false);
    let lists = Lists::of(5, 2);
    let classes = lists.every();
    let stated = [0, 1, 2];
    let pair = PairLists {
        prefill_places: Some(&stated),
        ..lists.under(&classes, &Open)
    };
    let refused = [0, 1, 3].map(|at| lists.prefill_id(at));
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        !refused.contains(&id)
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement).0, 2, "the caller's and the rule's");
    let outside = [lists.prefill_id(3), lists.prefill_id(4)];
    assert!(
        asked.borrow().iter().all(|id| !outside.contains(id)),
        "no prefill outside the caller's places is asked"
    );
    drop(placement);

    let older = [1, 2, 9];
    let mut kept: Option<Vec<u32>> = None;
    let held = hold_to_rule(&request, Some(pair.prefill), Some(&older), &mut kept);
    held.expect("the rule takes a stated prefill");
    assert_eq!(kept.as_deref(), Some(&[2][..]));
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn three_lists_with_no_item_are_held_to_the_rules_workers_as_their_pair() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(13, 13);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let (prefill, decode) = (lists.prefill_id(12), lists.decode_id(12));
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        id == prefill || id == decode
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, three_of(pair))
    };
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(lists.places(&placement), (12, 12));
    let first = both_given_up(lists.prefill_id(0), lists.decode_id(0));
    assert_eq!(
        said(&heard),
        [&first[..], &both_issued(prefill, decode)].concat(),
        "two decisions"
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// With no rule, later decisions still use whole lists here, without enumerating places.
#[test]
fn a_pair_that_states_no_rule_keeps_no_places() {
    let lists = Lists::of(3, 2);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let (mut prefills, mut decodes) = (None::<Vec<u32>>, None::<Vec<u32>>);
    let asked = hold_to_rule(&request, Some(pair.prefill), None, &mut prefills);
    asked.expect("no rule sheds nothing");
    let asked = hold_to_rule(&request, Some(pair.decode), None, &mut decodes);
    asked.expect("no rule sheds nothing");
    assert_eq!((prefills, decodes), (None, None));
}

/// Without a health filter both later decisions pick the unready prefill.
/// The rule sees that worker only in the list check.
#[test]
fn a_pairs_lists_are_asked_of_the_rule_once_a_call() {
    let (engine, _heard) = paired(false);
    let lists = Lists::of(2, 1);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let (held, decode) = (lists.prefill_id(1), lists.decode_id(0));
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.set(asked.get() + usize::from(id == held));
        id == held || id == decode
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!(asked.get(), 1, "the list is asked once");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Refuse the last prefill only on its first pick. A third decision on whole lists
/// would try a different, refused prefill.
#[test]
fn a_held_pairs_third_decision_is_held_to_the_rules_workers_too() {
    let (engine, _heard) = paired(false);
    let lists = Lists::of(6, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let (last, decode) = (lists.prefill_id(5), lists.decode_id(0));
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.set(asked.get() + usize::from(id == last));
        id == decode || (id == last && asked.get() != 2)
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine.place(&request).expect("the call's third decision");
    assert_eq!(lists.places(&placement), (5, 0));
    assert_eq!(asked.get(), 3, "the list, and two picks");
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_pairs_rule_that_panics_at_a_list_leaves_no_lease_behind() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(2, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let calls = Cell::new(0);
    let admits = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        assert!(calls.get() <= 2, "this rule panics");
        false
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(calls.get(), 3, "the two picks, then the first prefill");
    let given_up = both_given_up(lists.prefill_id(0), lists.decode_id(0));
    assert_eq!(said(&heard), given_up, "one decision");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The idle decode has no partner but blocks overload fallback until the rule excludes it.
#[test]
fn a_pair_shed_by_its_first_decision_is_decided_again_among_the_rules_workers() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(1, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..]]);
    let pair = lists.under(&classes, &Open);
    lists.decodes[0].set_overloaded(true);
    let refused = lists.decode_id(1);
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let placement = engine.place(&request).expect("the binding's fallback");
    assert_eq!(lists.places(&placement), (0, 0), "the overloaded decode");
    let taken = both_issued(lists.prefill_id(0), lists.decode_id(0));
    assert_eq!(said(&heard), taken, "the first decision issued nothing");
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_pair_shed_under_no_rule_keeps_its_shed() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(1, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..]]);
    let pair = lists.under(&classes, &Open);
    lists.decodes[0].set_overloaded(true);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = engine.place(&request).err()
    else {
        panic!("a shed");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "partnered"));
    assert!(said(&heard).is_empty(), "no decision issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Keeping the idle decode blocks fallback. Neither prefill has an open partner,
/// so the classic gateway also judges the decode side before checking prefill capacity.
#[test]
fn a_pair_shed_twice_does_not_wait_for_its_prefills_limit() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(2, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..], &[0][..]]);
    let gates = Gates(|prefill| prefill != 0, |_| true);
    let pair = lists.under(&classes, &gates);
    lists.decodes[0].set_overloaded(true);
    let refused = lists.prefill_id(1);
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != refused
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = engine.place(&request).err()
    else {
        panic!("a shed");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "partnered"));
    assert_eq!(asked.get(), 4, "the two lists, once");
    assert!(said(&heard).is_empty(), "no decision issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Here the extra decision leaves the first `NoEndpoints` intact except for its side.
/// With no accepted decode, the gateway checks all decodes and finds one below threshold.
#[test]
fn a_pair_shed_with_no_endpoint_whose_rule_takes_no_worker_of_a_list_keeps_its_shed() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(1, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..]]);
    let pair = lists.under(&classes, &Open);
    lists.decodes[0].set_overloaded(true);
    let prefill = lists.prefill_id(0);
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        id == prefill
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "partnered",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    let decodes = [0, 1].map(|at| lists.decode_id(at));
    assert_eq!(
        *asked.borrow(),
        [&[prefill][..], &decodes].concat(),
        "the prefill, then the decodes"
    );
    assert!(said(&heard).is_empty(), "no decision issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// With a worker accepted on each side, the held decision supersedes the first shed.
#[test]
fn a_pair_shed_whose_rules_workers_do_not_pair_is_answered_by_the_decision() {
    let (engine, _) = paired(false);
    let lists = Lists::of(1, 2);
    let classes = PartnerClasses::number(2, [&[0_u32][..]]);
    let pair = lists.under(&classes, &Open);
    lists.decodes[0].set_overloaded(true);
    let refused = lists.decode_id(0);
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != refused
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = engine.place(&request).err()
    else {
        panic!("a shed");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "partnered"));
    // Both sheds name the same reason and stage here. See `rows` for cases where they differ.
    assert_eq!(asked.get(), 3, "the two lists, once");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Without a health filter two unready picks exhaust the remaining attempts,
/// even though the rule also accepts a ready prefill.
#[test]
fn a_held_pairs_call_makes_three_decisions() {
    let (engine, heard) = paired(false);
    let lists = Lists::of(4, 1);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    lists.prefills[2].set_status(WorkerStatus::NotReady);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let refused = lists.prefill_id(0);
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    let decode = lists.decode_id(0);
    let given_up = [0, 1, 2].map(|at| both_given_up(lists.prefill_id(at), decode));
    assert_eq!(said(&heard), given_up.concat(), "three decisions");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
