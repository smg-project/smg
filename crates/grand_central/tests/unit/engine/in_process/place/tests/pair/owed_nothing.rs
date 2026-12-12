//! The cases of a pair of which the engine is owed nothing, through the
//! one call. The stock pair document takes no word of a lease, counts no
//! send and keeps no table of sessions: a pair it places holds no lease.
//!
//! The classic router keeps of a pair it picked the two workers' handles,
//! each with one empty word
//! (`model_gateway/src/routers/common/placement.rs:436-447` on main
//! `7ffb232e4`).

use super::*;
use crate::tracking::lease::TransportClass;

/// An engine that lives as long as the process, built under the stock
/// pair document over round robin on both sides.
fn stock() -> &'static InProcess {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

/// How many lease ids `engine` took so far.
fn ids(engine: &InProcess) -> u64 {
    engine.leases.0.load(atomic::Ordering::Relaxed)
}

/// A pair the stock document places holds no lease. Its placement names
/// its two workers and owes the engine nothing: no lease id is taken, and
/// its sends, its ends and its drop tell nobody. Where the route's rule
/// refuses the prefill every target of the first decision names, that
/// decision is passed over with nothing given up, and the call's second
/// decision names the other prefill. Before, every pair held a lease.
#[test]
fn a_pair_the_stock_document_places_holds_no_lease() {
    let engine = stock();
    let lists = Lists::of(2, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let before = ids(engine);
    let mut placement = engine.place(&request).expect("a pair of the lists");
    assert!(!placement.owes_events() && !placement.decode_chosen());
    let (prefill, decode) = lists.places(&placement);
    let named = (placement.id(), placement.decode_id());
    let placed = (lists.prefill_id(prefill), Some(lists.decode_id(decode)));
    assert_eq!(named, placed, "each worker by its own id");
    for side in [Side::Prefill, Side::Decode] {
        placement.sent(side);
    }
    for side in [Side::Prefill, Side::Decode] {
        placement.ended(side, Outcome::reported(200, TransportClass::Ok));
    }
    drop(placement);

    let refused = lists.prefill_id(0);
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let ruled = PlaceRequest {
        admits: Some(&admits),
        ..request
    };
    for _ in 0..2 {
        let placement = engine.place(&ruled).expect("the call's own asks");
        assert_eq!(lists.places(&placement), (1, 0), "past the refused prefill");
        assert!(!placement.owes_events());
    }
    assert_eq!(ids(engine), before, "no id is taken");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A pair placed under a document that takes no word holds no lease, so a
/// count of sends that a later document puts in force does not take its
/// dispatch: the send said behind the apply reaches no count. A single
/// request placed under such a document reads so too. A pair placed under
/// the counting document is leased and counted. Before, the earlier pair
/// held a lease, and the count in force took its send as the send of a
/// lease an earlier document issued.
#[test]
fn a_pair_sent_behind_an_apply_is_not_counted_where_it_holds_no_lease() {
    let engine = stock();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let mut earlier = engine.place(&request).expect("a pair of the lists");
    assert!(!earlier.owes_events());

    // The stock pair document whose sides count their sends.
    let counting = PolicySpec::pair_presets("least_load", "least_load");
    let mut counting = counting.expect("the pair presets");
    counting.generation = 2;
    let counting = AppliedSpec::validate(&counting).expect("the document validates");
    let applied = engine.apply(counting);
    applied.expect("a number above the standing one");
    // The prefill's sends, as each count in force reads them.
    let counted = || -> Vec<u32> {
        let row = Candidate {
            id: lists.prefill_id(0),
            ..Default::default()
        };
        let facts = RequestFacts::default();
        let counts = &engine.standing_spec().engine().sent_credits;
        let counts = counts.iter();
        counts
            .map(|count| count.read(&facts, &row).requests)
            .collect()
    };
    earlier.sent(Side::Prefill);
    earlier.sent(Side::Decode);
    assert_eq!(counted(), [0], "no lease, and no send is told");
    drop(earlier);

    let mut later = engine.place(&request).expect("a pair of the lists");
    assert!(later.owes_events(), "a count takes its sends");
    later.sent(Side::Prefill);
    assert_eq!(counted(), [1]);
    drop(later);
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A route's rule that panics where the walk asks it of a pair that holds
/// no lease passes its panic to the call's caller with nothing between.
/// No lease was issued, so none is given up: no id is taken, nobody is
/// told, and the same lists place the next request. A leased pair's walk
/// gives its lease up by name as the panic passes
/// (`a_rule_that_panics_loses_no_lease`).
#[test]
fn a_rule_that_panics_over_a_pair_that_holds_no_lease_owes_nothing() {
    let failing = |_: &dyn Worker| -> bool { panic!("the route's rule failed") };
    let engine = stock();
    let lists = Lists::of(1, 1);
    let classes = lists.every();
    let pair = lists.under(&classes, &Open);
    let plain = PlaceRequest::of(MODEL, WorkerLists::Pair(pair));
    let ruled = PlaceRequest {
        admits: Some(&failing),
        made: Default::default(),
        ..plain
    };
    let before = ids(engine);
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&ruled).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(ids(engine), before, "no id is taken");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    let placement = engine.place(&plain).expect("a pair of the lists");
    assert_eq!(lists.places(&placement), (0, 0));
    assert!(!placement.owes_events());
}
