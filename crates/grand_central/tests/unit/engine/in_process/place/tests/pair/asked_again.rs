//! A pair asked again inside one call keeps the decode its failed walk could send to: the
//! request takes one turn of its decode list.

use std::{cell::RefCell, collections::BTreeMap, fmt};

use super::*;
use crate::document::spec::{CanarySpec, PickSpec, ProfileNames};

/// Round robin on both sides with no filter: a prefill that is not ready stays a candidate.
fn unfiltered(decode: DecodePick) -> &'static InProcess {
    filtered(decode, &[], |_| {})
}

/// Round robin on both sides behind `filters` alone, under the document `edit` leaves.
fn filtered(
    decode: DecodePick,
    filters: &[&str],
    edit: impl FnOnce(&mut PolicySpec),
) -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = decode;
    for profile in document.profiles.values_mut() {
        let named = filters
            .iter()
            .map(|name| FilterSpec::Name((*name).to_owned()));
        profile.filter = named.collect();
    }
    edit(&mut document);
    hosted(engine_of(&document))
}

/// The decodes of twelve requests placed one after another.
fn twelve(engine: &'static InProcess, lists: &Lists, request: &PlaceRequest<'_>) -> Vec<usize> {
    let placed = || engine.place(request).expect("a placement");
    (0..12).map(|_| lists.places(&placed()).1).collect()
}

/// Whether `taken` names a list of `decodes` in its turn, from wherever its rotation stood.
fn in_turn(taken: &[usize], decodes: usize) -> bool {
    let turns = (0..taken.len()).map(|turn| (taken[0] + turn) % decodes);
    turns.eq(taken.iter().copied())
}

/// A host's header reader that runs `0` at each read.
struct Reads<'a>(&'a dyn Fn());

impl HeaderRead for Reads<'_> {
    fn header(&self, _: &str) -> Option<&[u8]> {
        (self.0)();
        None
    }
}

/// A host's admission that runs `0` at each prefill it is asked of: inside the decision.
struct Gate<'a>(&'a dyn Fn());

impl fmt::Debug for Gate<'_> {
    fn fmt(&self, to: &mut fmt::Formatter<'_>) -> fmt::Result {
        to.write_str("Gate")
    }
}

impl PairAdmission for Gate<'_> {
    fn has_capacity(&self, _: usize) -> bool {
        (self.0)();
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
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
            if !in_turn(&taken, decodes) {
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
    let taken = twelve(engine, &lists, &request);
    assert!(in_turn(&taken, 3), "{taken:?}");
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

/// A decode named among a dead prefill's narrower partners leaves the wider ones their turns.
#[test]
fn a_decode_named_among_narrower_partners_is_not_kept_among_wider_ones() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 3);
    // Prefill 0 pairs with every decode, and prefill 1 with decodes 0 and 1.
    let classes = PartnerClasses::number(3, [&[0_u32, 1, 2][..], &[0, 1][..]]);
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let mut taken = [0; 3];
    for decode in twelve(engine, &lists, &request) {
        taken[decode] += 1;
    }
    assert_eq!(taken, [4, 4, 4]);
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
    let taken = twelve(engine, &lists, &request);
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

/// A request placed while another is made or decided is asked again too: each keeps its own.
#[test]
fn a_request_placed_within_another_call_keeps_its_own_decode_and_leaves_that_calls() {
    let read_headers = |document: &mut PolicySpec| document.view.headers = vec!["x".to_owned()];
    let engine = filtered(DecodePick::WithPrefill, &[], read_headers);
    let mut out_of_turn = Vec::new();
    for decided in [false, true] {
        // Lists of other lengths: workers at one place bear one id, so no rotation is shared.
        let (lists, inner) = (Lists::of(3, 3), Lists::of(2, 2));
        let (classes, inner_classes) = (lists.every(), inner.every());
        lists.prefills[1].set_status(WorkerStatus::NotReady);
        inner.prefills[1].set_status(WorkerStatus::NotReady);
        let inners = WorkerLists::Pair(inner.under(&inner_classes, &Open));
        let nested = PlaceRequest::of(MODEL, inners);
        let within = RefCell::new(Vec::new());
        let place = || {
            let placement = engine.place(&nested).expect("a placement");
            within.borrow_mut().push(inner.places(&placement).1);
        };
        // From the host's header reader as the request is made, or from its gate in the decision.
        let (reads, gate) = (Reads(&place), Gate(&place));
        let admission: &dyn PairAdmission = if decided { &gate } else { &Open };
        let pair = WorkerLists::Pair(lists.under(&classes, admission));
        let mut request = PlaceRequest::of(MODEL, pair);
        if !decided {
            request.headers = &reads;
        }
        let taken = twelve(engine, &lists, &request);
        let within = within.borrow();
        if !(in_turn(&taken, 3) && within.len() >= 12 && in_turn(&within, 2)) {
            out_of_turn.push(format!("decided {decided}: {taken:?}, within {within:?}"));
        }
    }
    assert!(out_of_turn.is_empty(), "{out_of_turn:#?}");
}

/// A decode picked past the overload veto is kept, on its side's own lift and on the pair's default.
#[test]
fn a_decode_picked_past_the_overload_veto_is_kept() {
    let mut out_of_turn = Vec::new();
    for decodes in [true, false] {
        let engine = filtered(DecodePick::WithPrefill, &["not-overloaded"], |_| {});
        let lists = Lists::of(2, 2);
        let classes = lists.every();
        lists.prefills[1].set_status(WorkerStatus::NotReady);
        let over = if decodes {
            &lists.decodes
        } else {
            &lists.prefills
        };
        for worker in over.iter() {
            worker.set_overloaded(true);
        }
        let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
        let taken = twelve(engine, &lists, &request);
        if !in_turn(&taken, 2) {
            let side = if decodes { "decodes" } else { "prefills" };
            out_of_turn.push(format!("{side} over their thresholds: {taken:?}"));
        }
    }
    assert!(out_of_turn.is_empty(), "{out_of_turn:#?}");
}

/// A decode named among a prefill's narrower first partners is not kept over all partners.
#[test]
fn a_decode_named_among_narrower_first_partners_is_not_kept_among_all_partners() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 3);
    let classes = PartnerClasses::number_first(
        3,
        [(&[0, 1, 2][..], &[][..]), (&[0, 1, 2][..], &[0, 1][..])],
    );
    let mut taken = [0; 3];
    for _ in 0..12 {
        let seen = Cell::new(0_u32);
        let rule = |worker: &dyn Worker| {
            if worker.url() != lists.prefills[1].url() {
                return true;
            }
            seen.set(seen.get() + 1);
            seen.get() == 1
        };
        let request = PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        taken[lists.places(&placement).1] += 1;
    }
    assert_eq!(taken, [4, 4, 4]);
}

/// A speculative first ask takes no normal turn, so a later placement still takes one.
#[test]
fn a_turnless_first_ask_keeps_no_decode_for_a_later_placement() {
    let engine = unfiltered(DecodePick::WithPrefill);
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    let plain = || PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let decode =
        |request: &PlaceRequest<'_>| lists.places(&engine.place(request).expect("a placement")).1;
    let first = decode(&plain());
    let prefills = [lists.prefills[0].url(), lists.prefills[1].url()];
    let checks = Cell::new(0_u32);
    let rule = |worker: &dyn Worker| {
        if !prefills.contains(&worker.url()) {
            return true;
        }
        checks.set(checks.get() + 1);
        checks.get() > 5
    };
    let ruled = PlaceRequest {
        admits: Some(&rule),
        ..plain()
    };
    let taken = [first, decode(&ruled), decode(&plain())];
    assert!(in_turn(&taken, 3), "{taken:?}");
}

/// A keyless canary may switch profiles between asks, so the binding's own profile takes its turn.
#[test]
fn a_keyless_canary_that_changes_profile_keeps_no_decode() {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    for profile in document.profiles.values_mut() {
        profile.filter.clear();
    }
    document
        .profiles
        .get_mut("prefill")
        .expect("prefill")
        .filter = vec![FilterSpec::Name("healthy".to_owned())];
    let mut passthrough = document.profiles["decode"].clone();
    passthrough.pick = PickSpec::Name("passthrough".to_owned());
    document
        .profiles
        .insert("canary_prefill".into(), passthrough.clone());
    document
        .profiles
        .insert("canary_decode".into(), passthrough);
    let sides = BTreeMap::from([
        ("prefill".to_owned(), "canary_prefill".to_owned()),
        ("decode".to_owned(), "canary_decode".to_owned()),
    ]);
    document.bindings[0].canary = Some(CanarySpec {
        profile: ProfileNames::Sides(sides),
        percent: Some(50),
        tenants: Vec::new(),
        header: None,
    });
    let catalog = StageRegistry::builtin().following_first_decisions();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("a valid document");
    let engine = hosted(InProcess::new(spec));
    let lists = Lists::of(2, 3);
    let classes = lists.every();
    lists.prefills[0].set_status(WorkerStatus::NotReady);
    let request = PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)));
    let mut own = Vec::new();
    for _ in 0..48 {
        if let Ok(placement) = engine.place(&request) {
            if placement.decode_profile == Some("decode") {
                own.push(lists.places(&placement).1);
            }
        }
    }
    assert!(own.len() >= 20 && in_turn(&own, 3), "{own:?}");
}
