use super::*;
use crate::document::spec::ProfileNames;

const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

fn ruled<'a>(lists: EncodeLists<'a>, admits: WorkerRule<'a>) -> PlaceRequest<'a> {
    let items = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    PlaceRequest {
        admits: Some(admits),
        ..asking(lists, items)
    }
}

fn given_up(prefill: WorkerId, decode: WorkerId) -> [(String, WorkerId); 4] {
    let released = |worker| ("released CommitFailed".to_owned(), worker);
    [
        issued(prefill),
        issued(decode),
        released(prefill),
        released(decode),
    ]
}

fn first_given_up(heard: &[(String, WorkerId)]) -> (WorkerId, WorkerId) {
    assert!(heard.len() >= 4, "a decision given up: {heard:?}");
    let pair = (heard[0].1, heard[1].1);
    assert_eq!(heard[..4], given_up(pair.0, pair.1), "a decision given up");
    pair
}

#[test]
fn the_one_pair_a_rule_takes_in_two_long_lists_is_found_for_a_request_with_items() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([13, 13, 2], |_, _| false);
    three.workers[0][12].increment_load();
    three.workers[1][12].increment_load();
    let (prefill, decode) = (three.id(0, 12), three.id(1, 12));
    let encoders = [three.id(2, 0), three.id(2, 1)];
    let (calls, of_encoders) = (Cell::new(0), Cell::new(0));
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        let id = worker_id(worker);
        of_encoders.set(of_encoders.get() + usize::from(encoders.contains(&id)));
        id == prefill || id == decode
    };
    let request = ruled(three.lists((&[PLAIN; 2], &[1; 13])), &admits);
    let placement = engine.place(&request).expect("a placement");
    let (at_prefill, at_decode, at_encoders) = three.places(&placement);
    assert_eq!((at_prefill, at_decode), (12, 12), "the rule's one pair");
    assert_eq!(at_encoders.len(), 1, "the item's encoder");
    assert_eq!(
        calls.get(),
        2 * MAX_TARGETS + 26 + 2,
        "each target's two sides, the two lists, the pick's two sides"
    );
    assert_eq!(of_encoders.get(), 0, "the rule is asked of no encoder");
    let heard = heard.lock().clone();
    let first = first_given_up(&heard);
    assert!(
        first.0 != prefill && first.1 != decode,
        "another pair first"
    );
    assert_eq!(
        heard[4..],
        [issued(prefill), issued(decode)],
        "two decisions"
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_is_placed_on_the_rules_prefill_though_it_is_overloaded() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([2, 1, 1], |_, _| false);
    three.workers[0][1].set_overloaded(true);
    let (refused, decode) = (three.id(0, 0), three.id(1, 0));
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = ruled(three.lists((&[PLAIN], &[1; 2])), &admits);
    let placement = engine.place(&request).expect("the binding's fallback");
    assert_eq!(three.places(&placement), (1, 0, vec![0]));
    let taken = [issued(three.id(0, 1)), issued(decode)];
    assert_eq!(
        *heard.lock(),
        [&given_up(refused, decode)[..], &taken].concat(),
        "two decisions"
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_is_placed_on_the_rules_prefill_though_an_earlier_attempt_tried_it() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([2, 1, 1], |_, _| false);
    three.workers[0][1].increment_load();
    let (refused, decode) = (three.id(0, 0), three.id(1, 0));
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let tried = [three.id(0, 1)];
    let retry = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..ruled(three.lists((&[PLAIN], &[1; 2])), &admits)
    };
    let placement = engine
        .place(&retry)
        .expect("tried, and the rule's one prefill");
    assert_eq!(three.places(&placement), (1, 0, vec![0]));
    let taken = [issued(three.id(0, 1)), issued(decode)];
    assert_eq!(
        *heard.lock(),
        [&given_up(refused, decode)[..], &taken].concat(),
        "two decisions"
    );
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_whose_rule_takes_no_worker_of_a_list_is_shed_under_its_name() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([3, 2, 1], |_, _| false);
    three.workers[1][1].set_status(WorkerStatus::NotReady);
    let prefills = [0, 1, 2].map(|at| three.id(0, at));
    let decodes = [0, 1].map(|at| three.id(1, at));
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        prefills.contains(&id)
    };
    let request = ruled(three.lists((&[PLAIN], &[1; 3])), &admits);
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    let asked = asked.borrow();
    let lists = [&prefills[..], &decodes].concat();
    assert!(
        asked.ends_with(&lists),
        "the prefills, then the decodes: {asked:?}"
    );
    let picks = &asked[..asked.len() - lists.len()];
    assert!(
        !picks.is_empty() && picks.iter().all(|id| *id != decodes[1]),
        "a decode that is not ready is asked as no pick: {picks:?}"
    );
    let heard = heard.lock().clone();
    let first = first_given_up(&heard);
    assert!(
        prefills.contains(&first.0) && first.1 == decodes[0] && heard.len() == 4,
        "one decision"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_requests_rule_whose_workers_do_not_pair_is_answered_by_the_decision() {
    let (engine, _) = hearing(fewest(DecodePick::default()));
    let mut three = Three::of([2, 2, 1], |_, _| false);
    three.partners = PartnerClasses::number(2, [&[0_u32][..], &[1][..]]);
    let (prefill, decode) = (three.id(0, 0), three.id(1, 1));
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        id == prefill || id == decode
    };
    let request = ruled(three.lists((&[PLAIN], &[1; 2])), &admits);
    let answer = engine.place(&request).err();
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = answer
    else {
        panic!("a shed: {answer:?}");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "partnered"));
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_rules_prefill_that_hands_to_no_encoder_sheds_an_encode_request_by_its_decision() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([2, 1, 1], |_, _| false);
    let (refused, decode) = (three.id(0, 0), three.id(1, 0));
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = ruled(three.lists((&[PLAIN], &[1, 2])), &admits);
    let answer = engine.place(&request).err();
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = answer
    else {
        panic!("a shed: {answer:?}");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "places"));
    assert_eq!(
        *heard.lock(),
        given_up(refused, decode),
        "one decision issued"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_held_encode_request_whose_prefills_are_at_their_limit_answers_the_word_its_caller_waits_on() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([2, 1, 1], |_, _| false);
    let gates = Capacity(|prefill| prefill != 1);
    let whole = three.lists((&[PLAIN], &[1; 2]));
    let lists = EncodeLists {
        pair: PairLists {
            admission: &gates,
            ..whole.pair
        },
        ..whole
    };
    let (refused, decode) = (three.id(0, 0), three.id(1, 0));
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = ruled(lists, &admits);
    assert_eq!(engine.place(&request).err(), Some(Unplaced::PrefillsFull));
    assert_eq!(
        *heard.lock(),
        given_up(refused, decode),
        "one decision issued"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_asks_its_rule_ahead_of_the_wait() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([1, 1, 1], |_, _| false);
    let gates = Capacity(|_| false);
    let whole = three.lists((&[PLAIN], &[1]));
    let lists = EncodeLists {
        pair: PairLists {
            admission: &gates,
            ..whole.pair
        },
        ..whole
    };
    let refused = three.id(0, 0);
    let asks = Cell::new(0_u32);
    let admits = |worker: &dyn Worker| {
        asks.set(asks.get() + 1);
        worker_id(worker) != refused
    };
    let answered = |items: EncodeItems<'_>| {
        asks.set(0);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..asking(lists, items)
        };
        (engine.place(&request).err(), asks.get())
    };
    let ruled_out = || {
        Some(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "admits",
            retry_after_secs: 1,
            side: None,
        })
    };
    let no_item = EncodeItems::default();
    assert_eq!(answered(no_item), (ruled_out(), 1), "its pair's alone");
    let one_item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    assert_eq!(answered(one_item), (ruled_out(), 1), "the pass is laid");
    assert!(heard.lock().is_empty(), "nothing issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn the_rule_is_asked_among_the_places_an_encode_requests_caller_states() {
    let (engine, _) = hearing(fewest(DecodePick::default()));
    let three = Three::of([5, 2, 1], |_, _| false);
    three.workers[0][2].increment_load();
    let stated = [0, 1, 2];
    let whole = three.lists((&[PLAIN], &[1; 5]));
    let lists = EncodeLists {
        pair: PairLists {
            prefill_places: Some(&stated),
            ..whole.pair
        },
        ..whole
    };
    let refused = [0, 1, 3].map(|at| three.id(0, at));
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        !refused.contains(&id)
    };
    let request = ruled(lists, &admits);
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement).0, 2, "the caller's and the rule's");
    drop(placement);
    let asked = asked.borrow();
    let outside = [three.id(0, 3), three.id(0, 4)];
    assert!(
        asked.iter().all(|id| !outside.contains(id)),
        "no prefill outside the caller's places is asked"
    );
    let of_list = stated.map(|at| three.id(0, at as usize));
    assert!(
        asked.windows(3).any(|asked| asked == of_list),
        "the caller's three prefills, in the list's order: {asked:?}"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_requests_lists_are_asked_of_the_rule_once_a_call() {
    let (engine, _) = hearing(keeping());
    let three = Three::of([2, 1, 1], |_, _| false);
    three.workers[0][1].set_status(WorkerStatus::NotReady);
    let (held, decode) = (three.id(0, 1), three.id(1, 0));
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.set(asked.get() + usize::from(id == held));
        id == held || id == decode
    };
    let request = ruled(three.lists((&[PLAIN], &[1; 2])), &admits);
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!(asked.get(), 1, "the list is asked once");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_held_encode_requests_third_decision_is_held_to_the_rules_workers_too() {
    let (engine, _) = hearing(fewest(DecodePick::default()));
    let three = Three::of([6, 1, 1], |_, _| false);
    three.workers[0][5].increment_load();
    let (last, decode) = (three.id(0, 5), three.id(1, 0));
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.set(asked.get() + usize::from(id == last));
        id == decode || (id == last && asked.get() != 2)
    };
    let request = ruled(three.lists((&[PLAIN], &[1; 6])), &admits);
    let placement = engine.place(&request).expect("the call's third decision");
    assert_eq!(three.places(&placement), (5, 0, vec![0]));
    assert_eq!(asked.get(), 3, "the list, and two picks");
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_requests_rule_that_panics_at_a_list_leaves_no_lease_behind() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let three = Three::of([2, 1, 1], |_, _| false);
    let calls = Cell::new(0);
    let admits = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        assert!(calls.get() <= 2, "this rule panics");
        false
    };
    let request = ruled(three.lists((&[PLAIN], &[1; 2])), &admits);
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(calls.get(), 3, "the two picks, then the first prefill");
    let heard = heard.lock().clone();
    let first = first_given_up(&heard);
    assert!(
        first.1 == three.id(1, 0) && heard.len() == 4,
        "one decision"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encoder_that_cannot_be_sent_to_holds_the_pair_to_the_rules_workers_too() {
    let (engine, heard) = hearing(keeping());
    let three = Three::of([2, 2, 2], |_, _| false);
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        true
    };
    let request = ruled(three.lists((&[PLAIN; 2], &[1; 2])), &admits);
    let placement = engine.place(&request).expect("the call's second decision");
    assert_eq!(three.places(&placement).2, vec![1], "the other encoder");
    let lists = [0, 1].map(|list| [0, 1].map(|at| three.id(list, at)));
    let asked = asked.borrow();
    let of_lists = [&lists[0][..], &lists[1]].concat();
    assert!(
        asked.windows(4).any(|asked| asked == of_lists),
        "the prefills, then the decodes: {asked:?}"
    );
    assert_eq!(heard.lock().len(), 6, "one decision given up, one taken");
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_shed_by_its_first_decision_is_decided_again_among_the_rules_workers() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let mut three = Three::of([1, 2, 1], |_, _| false);
    three.partners = PartnerClasses::number(2, [&[0_u32][..]]);
    three.workers[1][0].set_overloaded(true);
    let refused = three.id(1, 1);
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = ruled(three.lists((&[PLAIN], &[1])), &admits);
    let placement = engine.place(&request).expect("the binding's fallback");
    assert_eq!(three.places(&placement), (0, 0, vec![0]));
    let taken = [issued(three.id(0, 0)), issued(three.id(1, 0))];
    assert_eq!(*heard.lock(), taken, "the first decision issued nothing");
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_shed_under_no_rule_keeps_its_shed() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let mut three = Three::of([1, 2, 1], |_, _| false);
    three.partners = PartnerClasses::number(2, [&[0_u32][..]]);
    three.workers[1][0].set_overloaded(true);
    let items = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let request = asking(three.lists((&[PLAIN], &[1])), items);
    let answer = engine.place(&request).err();
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = answer
    else {
        panic!("a shed: {answer:?}");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "partnered"));
    assert!(heard.lock().is_empty(), "no decision issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_shed_with_no_endpoint_whose_rule_takes_no_worker_of_a_list_keeps_its_shed() {
    let (engine, heard) = hearing(fewest(DecodePick::default()));
    let mut three = Three::of([1, 2, 1], |_, _| false);
    three.partners = PartnerClasses::number(2, [&[0_u32][..]]);
    three.workers[1][0].set_overloaded(true);
    let prefill = three.id(0, 0);
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        asked.borrow_mut().push(id);
        id == prefill
    };
    let request = ruled(three.lists((&[PLAIN], &[1])), &admits);
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "partnered",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    let decodes = [0, 1].map(|at| three.id(1, at));
    assert_eq!(
        *asked.borrow(),
        [&[prefill][..], &decodes].concat(),
        "the prefill, then the decodes"
    );
    assert!(heard.lock().is_empty(), "no decision issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_shed_as_saturated_over_its_encoders_keeps_its_shed() {
    let mut document = fewest(DecodePick::default());
    for binding in &mut document.bindings {
        binding.overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    let (engine, heard) = hearing(document);
    let three = Three::of([2, 2, 1], |_, _| false);
    three.workers[2][0].set_overloaded(true);
    let items = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let unruled = asking(three.lists((&[PLAIN], &[1; 2])), items);
    let under_no_rule = engine.place(&unruled).err();
    let saturated = |answer: &Option<Unplaced>| {
        matches!(
            answer,
            Some(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        )
    };
    assert!(saturated(&under_no_rule), "{under_no_rule:?}");

    let calls = Cell::new(0);
    let admits = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        true
    };
    let request = ruled(three.lists((&[PLAIN], &[1; 2])), &admits);
    assert_eq!(engine.place(&request).err(), under_no_rule, "the same shed");
    assert_eq!(calls.get(), 0, "no rule is asked behind such a shed");
    assert!(heard.lock().is_empty(), "no decision issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_shed_over_its_encoders_keeps_its_shed_whatever_its_rule_takes() {
    for decode_over in [false, true] {
        let mut document = fewest(DecodePick::default());
        for binding in &mut document.bindings {
            binding.overload = Some(OverloadSpec {
                shed_when_all_vetoed: true,
                ..OverloadSpec::default()
            });
        }
        let (engine, heard) = hearing(document);
        let three = Three::of([1, 1, 1], |_, _| false);
        three.workers[2][0].set_overloaded(true);
        three.workers[1][0].set_overloaded(decode_over);
        let items = EncodeItems {
            keys: &KEYS,
            ..EncodeItems::default()
        };
        let unruled = asking(three.lists((&[PLAIN], &[1])), items);
        let under_no_rule = engine.place(&unruled).err();
        assert!(
            matches!(
                under_no_rule,
                Some(Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                })
            ),
            "{under_no_rule:?}"
        );

        let decode = three.id(1, 0);
        let calls = Cell::new(0);
        let admits = |worker: &dyn Worker| {
            calls.set(calls.get() + 1);
            worker_id(worker) == decode
        };
        let request = ruled(three.lists((&[PLAIN], &[1])), &admits);
        let answer = engine.place(&request).err();
        assert_eq!(answer, under_no_rule, "the decode over: {decode_over}");
        assert_eq!(calls.get(), 0, "no rule is asked behind such a shed");
        assert!(heard.lock().is_empty(), "no decision issued");
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

#[test]
fn an_encoders_shed_is_told_from_a_pairs_under_one_profile_for_both_sides() {
    let mut document = fewest(DecodePick::default());
    for binding in &mut document.bindings {
        let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
            panic!("expected profiles by side");
        };
        let prefill = sides.get("prefill").cloned();
        let prefill = prefill.expect("the prefill side's profile");
        sides.insert("encode".to_owned(), prefill);
    }
    let mut shedding = document.clone();
    for binding in &mut shedding.bindings {
        binding.overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    let calls = Cell::new(0);

    let (engine, heard) = hearing(shedding);
    let three = Three::of([2, 2, 1], |_, _| false);
    three.workers[2][0].set_overloaded(true);
    let admits = |_: &dyn Worker| {
        calls.set(calls.get() + 1);
        true
    };
    let request = ruled(three.lists((&[PLAIN], &[1; 2])), &admits);
    let answer = engine.place(&request).err();
    assert!(
        matches!(
            answer,
            Some(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "{answer:?}"
    );
    assert_eq!(calls.get(), 0, "no rule is asked behind such a shed");
    assert!(heard.lock().is_empty(), "no decision issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));

    let (engine, _) = hearing(document);
    let mut three = Three::of([1, 2, 1], |_, _| false);
    three.partners = PartnerClasses::number(2, [&[0_u32][..]]);
    three.workers[1][0].set_overloaded(true);
    let refused = three.id(1, 1);
    let admits = |worker: &dyn Worker| {
        calls.set(calls.get() + 1);
        worker_id(worker) != refused
    };
    let request = ruled(three.lists((&[PLAIN], &[1])), &admits);
    let placement = engine.place(&request).expect("the binding's fallback");
    assert_eq!(three.places(&placement), (0, 0, vec![0]));
    assert!(calls.get() >= 3, "the two lists are asked: {}", calls.get());
    drop(placement);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_shed_over_the_encoders_behind_the_rule_is_no_word_of_the_rules_prefills() {
    let mut document = fewest(DecodePick::default());
    for binding in &mut document.bindings {
        binding.overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    let (engine, _) = hearing(document);
    let three = Three::of([1, 1, 1], |_, _| false);
    let (prefill, decode) = (three.id(0, 0), three.id(1, 0));
    let marked = Cell::new(false);
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        if id == decode {
            three.workers[2][0].set_overloaded(true);
            marked.set(true);
        }
        id == prefill
    };
    let request = ruled(three.lists((&[PLAIN], &[1])), &admits);
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    assert!(marked.get(), "the rule was asked of the decode");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
