//! A pair asked again inside one call keeps the decode its failed walk could send to: the
//! request takes one turn of its decode list.

use super::*;

/// Round robin on both sides with no filter: a prefill that is not ready stays a candidate.
fn unfiltered(decode: DecodePick) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = decode;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    hosted(engine_of(&document))
}

/// Issue 13252: behind a dead prefill each request asked again took two decode turns.
#[test]
fn a_pair_asked_again_behind_a_dead_prefill_takes_one_decode_turn() {
    let every = |_: &dyn Worker| true;
    let cases = [
        (false, DecodePick::WithPrefill),
        (true, DecodePick::WithPrefill),
        (false, DecodePick::AfterPrefill),
    ];
    let mut out_of_turn = Vec::new();
    for (prefills, decodes) in [(2, 2), (3, 3), (2, 4)] {
        for (ruled, pick) in cases {
            let engine = unfiltered(pick);
            let lists = Lists::of(prefills, decodes);
            let classes = lists.every();
            lists.prefills[1].set_status(WorkerStatus::NotReady);
            let request = PlaceRequest {
                admits: ruled.then_some(&every as WorkerRule<'_>),
                decode_again: true,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            // Twelve requests: whole rounds of two, three and four decodes.
            let placed: Vec<(usize, usize)> = (0..12)
                .map(|_| lists.places(&engine.place(&request).expect("a placement")))
                .collect();
            let case = format!("{prefills} prefills, {decodes} decodes, ruled {ruled}, {pick:?}");
            assert!(placed.iter().all(|&(prefill, _)| prefill != 1), "{case}");
            let taken: Vec<usize> = placed.iter().map(|&(_, decode)| decode).collect();
            let in_turn = (0..12).map(|turn| (taken[0] + turn) % decodes);
            if !in_turn.eq(taken.iter().copied()) {
                out_of_turn.push(format!("{case}: decodes {taken:?}"));
            }
        }
    }
    assert!(out_of_turn.is_empty(), "{out_of_turn:#?}");
}

/// A route's rule may place a request on the thread: the kept decode stays its own call's.
#[test]
fn a_rule_that_places_a_request_leaves_the_kept_decode_to_its_own_call() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let (lists, other) = (Lists::of(2, 3), Lists::of(1, 2));
    let (classes, other_classes) = (lists.every(), other.every());
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let others = WorkerLists::Pair(other.under(&other_classes, &Open));
    let nested = PlaceRequest::of(MODEL, others);
    let rule = |_: &dyn Worker| engine.place(&nested).is_ok();
    let request = PlaceRequest {
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placed = || engine.place(&request).expect("a placement");
    let taken: Vec<usize> = (0..12).map(|_| lists.places(&placed()).1).collect();
    let in_turn = (0..12).map(|turn| (taken[0] + turn) % 3);
    assert!(in_turn.eq(taken.iter().copied()), "{taken:?}");
}

/// The next ask picks its decode among the next prefill's partners where the kept one is none.
#[test]
fn a_kept_decode_that_does_not_pair_with_the_next_prefill_is_not_kept() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 2);
    // Prefill 0 pairs with decode 0 alone, and prefill 1 with decode 1.
    let classes = PartnerClasses::number(2, [&[0_u32][..], &[1][..]]);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    for _ in 0..4 {
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(lists.places(&placement), (0, 0), "a pair of one class");
    }
}

/// Beside a decode that is not ready, the kept decode is the first the failed walk could send to.
#[test]
fn a_pair_asked_again_keeps_the_first_decode_its_walk_could_send_to() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 4);
    let classes = lists.every();
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    lists.decodes[0].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let taken: Vec<usize> = (0..12)
        .map(|_| {
            lists
                .places(&engine.place(&request).expect("a placement"))
                .1
        })
        .collect();
    // The decode list's turns 0, 1, 2 and 3 land on the decodes 1, 1, 2 and 3.
    let by_turn = [1, 1, 2, 3];
    let from = |first: usize| (0..12).map(move |turn| by_turn[(first + turn) % 4]);
    let in_turn = (0..4).any(|first| from(first).eq(taken.iter().copied()));
    assert!(in_turn, "{taken:?}");
}

/// A call that places nobody takes one decode turn and leaves no decode kept for the next.
#[test]
fn a_call_that_places_nobody_keeps_no_decode_for_the_next_request() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 5);
    let classes = lists.every();
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let placed = || engine.place(&request).expect("a placement");
    let decode = || lists.places(&placed()).1;
    let first = decode();
    for prefill in lists.prefills.iter() {
        prefill.set_status(WorkerStatus::NotReady);
    }
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    for prefill in lists.prefills.iter() {
        prefill.set_status(WorkerStatus::Ready);
    }
    assert_eq!([decode(), decode()], [(first + 2) % 5, (first + 3) % 5]);
}
