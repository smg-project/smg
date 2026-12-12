//! The cases of an admission's limits at a place that its picker's draw of
//! two rows decides: the call that places a request charges it ahead of
//! the draw, once, and no request is made.

use super::*;
use crate::engine::decision::ShedReason;

/// Whether a whole decision of a request made ran over the list that
/// `members` lends: its judge asks the list its word, and no draw does.
fn judged(engine: &'static InProcess, members: &PublishedList) -> bool {
    let own = engine.loaded().members_of(members.lent());
    own.load_limits[0].get().is_some()
}

/// A place that its picker's draw decides but for a limit says so. The
/// engine names its profile for the call that draws a request's place, and
/// the document asks that draw first, as under no admission. One pick
/// decides no request of it, charged or not, and a caller that asks for
/// picks alone is named the stage it is named under no admission. An
/// admission that states a load limit beside its rate limits judges a
/// request, and no draw decides its place.
#[test]
fn a_place_drawn_but_for_a_limit_keeps_its_draw() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 3 }]);
    let way = |engine: &InProcess| {
        let document = engine.in_force();
        let place = document.spec.engine().place_for(MODEL, Phase::Single);
        let Place::NotAlone { in_the_way, .. } = place else {
            panic!("a place that is alone, or none");
        };
        in_the_way
    };
    let free = hosted(&stock("power_of_two"));
    assert_eq!(free.in_force().single_first, SingleFirst::Drawn);
    assert!(
        !free.in_force().first_ask.draws_charged,
        "no place is charged"
    );
    let engine = hosted(&limiting(stock("power_of_two"), 1, limits.clone()));
    assert_eq!(way(engine), way(free), "the stage, as under no admission");
    assert_ne!(way(engine), InTheWay::Admission);
    let document = engine.in_force();
    let asked = document.spec.engine();
    assert!(asked.alone_for(MODEL, Phase::Single).is_none());
    assert!(asked.drawn_charged_for(MODEL, Phase::Single).is_some());
    assert!(asked.draws_charged() && asked.singles_drawn());
    assert!(!asked.picks_charged() && !asked.singles_alone());
    assert!(document.first_ask.draws_charged && !document.first_ask.picks_charged);
    assert_eq!(document.single_first, SingleFirst::Drawn);
    // A load limit beside the rate limit: the admission judges, and no draw
    // decides.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let mut both = admitting(stock("power_of_two"), 1, load_limits);
    for admission in both.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let engine = hosted(&both);
    let document = engine.in_force();
    let asked = document.spec.engine();
    assert!(asked.drawn_charged_for(MODEL, Phase::Single).is_none());
    assert!(!asked.draws_charged() && !asked.singles_drawn());
    assert!(!document.first_ask.draws_charged);
    assert_eq!(document.single_first, SingleFirst::Decision);
}

/// A plain single request of a place that a draw decides but for a limit
/// is charged and drawn, and no request is made. It is charged once ahead
/// of the draw, in each limit, by the tenant and the size that it states.
/// No request of the list is judged behind the draws.
///
/// A request that its host says it asks again is drawn too, and charged
/// nothing. A retry is a request made, as before: its whole decision
/// charges nothing.
///
/// The limits state requests alone. Under a limit of tokens the place's
/// request takes its whole decision and a lease, whose end trues it up
/// (`limits/trued.rs`).
#[test]
fn a_plain_request_under_a_limit_alone_is_charged_and_drawn() {
    let limits = json!([
        { "by": "admission", "requests_per_minute": 600 },
        { "by": "tenant", "requests_per_minute": 600 },
    ]);
    let engine = hosted(&limiting(stock("power_of_two"), 1, limits));
    assert_eq!(engine.in_force().single_first, SingleFirst::Drawn);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    let place = |request: &PlaceRequest<'_>| {
        let placed = engine.place(request).expect("a placement");
        let mut workers = list.iter();
        assert!(workers.any(|worker| Arc::ptr_eq(worker, &placed.worker)));
    };
    for _ in 0..6 {
        place(&asked(Some("a"), 0, lists));
    }
    let six = [([6, 0, 0, 0, 0], 1), ([6, 0, 0, 0, 0], 1)];
    assert_eq!(limits_of(engine), six, "one charge a draw in each limit");
    assert!(!judged(engine, &members), "no whole decision ran");
    let again = PlaceRequest {
        asked_again: true,
        ..asked(Some("a"), 0, lists)
    };
    place(&again);
    assert_eq!(limits_of(engine), six, "an ask made again charges nothing");
    assert!(!judged(engine, &members), "and it is drawn all the same");
    place(&asked(Some("a"), 1, lists));
    assert_eq!(limits_of(engine), six, "a retry charges nothing");
    assert!(judged(engine, &members), "a retry is a request made");
    // A tenant stated by its fingerprint, as a gateway states it, is
    // charged in a counter of its own.
    let hashed = PlaceRequest {
        tenant_hash: 9,
        ..asked(None, 0, lists)
    };
    place(&hashed);
    let seven = [([7, 0, 0, 0, 0], 1), ([7, 0, 0, 0, 0], 2)];
    assert_eq!(limits_of(engine), seven);
}

/// A request whose draw names nobody is charged once: ahead of the draw.
/// The decision that answers behind the draw names its shed and charges
/// nothing more, and no request is made for it.
#[test]
fn a_request_whose_draw_names_nobody_is_charged_once() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let engine = hosted(&limiting(stock("power_of_two"), 1, limits));
    assert_eq!(engine.in_force().single_first, SingleFirst::Drawn);
    let list = pool(2);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = asked(Some("a"), 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&request).is_err(), "no worker can be sent to");
    assert_eq!(limits_of(engine), [([1, 0, 0, 0, 0], 1)], "one charge");
    assert!(!judged(engine, &members), "no request was made");
}

/// The charge is the binding's: under a spec of two bindings that a draw
/// decides, a request of the binding that names the limit is charged and
/// drawn, and a request of the other is drawn and charged nothing.
#[test]
fn a_draw_charges_the_binding_that_names_the_limit_alone() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let mut document = limiting(stock("power_of_two"), 1, limits);
    let mut free = document.bindings[0].clone();
    free.matcher.model = "free".to_owned();
    free.admission = None;
    document.bindings.insert(0, free);
    let engine = hosted(&document);
    let in_force = engine.in_force();
    assert_eq!(in_force.single_first, SingleFirst::Drawn);
    assert!(
        in_force.first_ask.draws_charged,
        "one place of the two is charged"
    );
    let asked = in_force.spec.engine();
    assert!(asked.alone_for("free", Phase::Single).is_some());
    assert!(asked.drawn_charged_for("free", Phase::Single).is_none());
    assert!(asked.drawn_charged_for(MODEL, Phase::Single).is_some());
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    for model in ["free", MODEL, "free", MODEL, "free"] {
        let request = PlaceRequest::of(model, lists);
        drop(engine.place(&request).expect("a placement"));
    }
    assert_eq!(limits_of(engine), [([2, 0, 0, 0, 0], 1)]);
    assert!(!judged(engine, &members), "no whole decision ran");
}

/// A spec that mixes a place a draw decides but for a limit with a place
/// of a whole decision keeps the whole decision: a request of the limited
/// place is made, and its decision charges it once.
#[test]
fn a_spec_that_mixes_a_charged_draw_with_a_whole_decision_stays_whole() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let mut document = limiting(stock("power_of_two"), 1, limits);
    let whole = stock("least_load");
    let (name, profile) = whole.profiles.iter().next().expect("the preset's profile");
    document.profiles.insert(name.clone(), profile.clone());
    let mut other = whole.bindings[0].clone();
    other.matcher.model = "whole".to_owned();
    document.bindings.insert(0, other);
    let engine = hosted(&document);
    let in_force = engine.in_force();
    assert_eq!(in_force.single_first, SingleFirst::Decision);
    assert!(!in_force.first_ask.draws_charged, "no draw is asked first");
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    for _ in 0..3 {
        let request = asked(Some("a"), 0, lists);
        drop(engine.place(&request).expect("a placement"));
    }
    assert_eq!(limits_of(engine), [([3, 0, 0, 0, 0], 1)]);
    assert!(judged(engine, &members), "each is a request made");
}

/// A plain request that a limit in `enforce` refuses at a place a draw
/// decides but for the charge is shed with no request made: under the
/// limits' name, with the seconds until the budget has room for it. A
/// request that its host says it asks again is drawn, and judged by no
/// limit.
#[test]
fn a_request_that_a_limit_refuses_ahead_of_its_draw_is_shed_with_none_made() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]);
    let engine = hosted(&limiting(stock("power_of_two"), 1, limits));
    assert_eq!(engine.in_force().single_first, SingleFirst::Drawn);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let lists = WorkerLists::Single(members.lent());
    for _ in 0..2 {
        let request = asked(Some("a"), 0, lists);
        drop(engine.place(&request).expect("a placement"));
    }
    let refused = engine.place(&asked(Some("a"), 0, lists)).err();
    let Some(Unplaced::Shed {
        reason,
        emptied_by,
        retry_after_secs,
        side,
    }) = refused
    else {
        panic!("a request over the budget is shed");
    };
    assert_eq!(
        (reason, emptied_by, side),
        (ShedReason::FlowLimit, "admission-limit", None)
    );
    assert!(
        (1..=30).contains(&retry_after_secs),
        "{retry_after_secs} seconds"
    );
    assert_eq!(limits_of(engine), [([2, 1, 0, 0, 0], 1)]);
    assert!(!judged(engine, &members), "no whole decision ran");
    let again = PlaceRequest {
        asked_again: true,
        ..asked(Some("a"), 0, lists)
    };
    drop(engine.place(&again).expect("a placement"));
    assert_eq!(limits_of(engine), [([2, 1, 0, 0, 0], 1)]);
    assert!(!judged(engine, &members), "and it is drawn all the same");
}
