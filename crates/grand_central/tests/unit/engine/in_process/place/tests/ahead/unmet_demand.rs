//! The cases of a single request whose hard demand a worker of its list
//! fails, asked through the call ([`held_to_demand`]). Under the crate's
//! own rotation a first attempt is held to the workers that meet the
//! demand and is one pick among them. It lands where its decision landed
//! it, turn for turn, and where a rule that takes the same workers lands
//! a request, and no request is made for it. Its demand holds where no
//! worker that meets it is ready, and a demand no worker meets is refused
//! as it was. A retry, a ruled request and a request of a place that takes
//! no turns are asked their decision, as they were. So is every such
//! request under a document that names a source of a routing value, or
//! that asks more of a pick than its place.
//!
//! A pick and a decision answer alike, so a case tells the two apart by
//! what the request was shown. Its document lists a header in its view
//! ([`showing`]): a request that is made is shown the header, and a pick
//! reads none. A case reads too whether a call was held, and to which
//! places, in a call of its own ([`asked`]): the hold opens where one pick
//! can follow it, and nowhere else.

use super::{
    met_demand::{kinds, over, stating, stating_facts, HELD},
    *,
};
use crate::engine::{in_process::place::single::not_plain, records::HeldPlaces};

/// The header a case's document lists in its view. No stage reads it: a
/// request that is made is shown it, and a pick reads no header.
const SHOWN: &str = "x-shown";

/// `document` at its first generation, with [`SHOWN`] in its view.
fn showing(mut document: PolicySpec) -> &'static InProcess {
    document.generation = 1;
    document.view.headers.push(SHOWN.to_owned());
    hosted(engine_of(&document))
}

/// The stock preset `name` under [`showing`].
fn preset_showing(name: &str) -> &'static InProcess {
    showing(PolicySpec::preset(name).expect("a built-in preset"))
}

/// A request over `members`, held to [`HELD`] or stating no demand, whose
/// headers count their reads.
fn shown_over<'a>(
    members: &'a PublishedList,
    held: bool,
    shown: &'a target::Counted<'a>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        headers: shown,
        ..over(members, held)
    }
}

/// What the not-plain arm of a first ask did with a request ([`asked`]).
#[derive(Debug)]
struct Asked {
    /// The place of the list the request landed on, or its refusal.
    landed: Result<usize, Unplaced>,
    /// Whether the request was made: it was shown a header.
    made: bool,
    /// The places the call was held to: `None` where to none.
    held_to: Option<Vec<u32>>,
}

/// `request` over `members`, asked of the not-plain arm of a first ask
/// ([`not_plain`]) as the call asks it: with a call of its own. That call
/// is read behind the answer, and `shown`, the request's headers, says
/// whether a header was read for it.
fn asked(
    engine: &'static InProcess,
    request: &PlaceRequest<'_>,
    shown: &target::Counted<'_>,
    list: &[Arc<dyn Worker>],
    members: &PublishedList,
) -> Asked {
    let before = shown.every.get();
    let mut call = Call::default();
    let answer = not_plain(engine.loaded(), request, Some(members.lent()), &mut call);
    Asked {
        landed: answer.map(|placement| place_in(list, &placement)),
        made: shown.every.get() != before,
        held_to: call.admitted.map(|places| places.to_vec()),
    }
}

/// A routing value by the request's own id, as the view states its
/// source.
fn by_id() -> RoutingKeySpec {
    let rid = KeySourceSpec {
        rid: true,
        ..KeySourceSpec::default()
    };
    RoutingKeySpec {
        sources: vec![rid],
        strip_lineage: false,
    }
}

/// A list of four whose first worker states another runtime than
/// [`HELD`].
fn first_on_another() -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    stating(4, |at| if at == 0 { HELD + 1 } else { HELD })
}

/// A request held to [`HELD`] over `members` that states an id.
fn held_with_id(members: &PublishedList) -> PlaceRequest<'_> {
    PlaceRequest {
        request_id: Some("request-1"),
        ..over(members, true)
    }
}

/// A first attempt whose demand a worker of its list fails lands where its
/// decision landed it, turn for turn, and where a rule that takes the same
/// workers lands a request. Three engines of the stock rotation's document
/// each take a list of six whose first and fourth workers state another
/// runtime and whose fifth is not ready. One is asked twenty held requests
/// through the call. One is asked the decision of each such request, as
/// the call asked it before. One is asked twenty requests that state no
/// demand, under a rule that takes the four workers on the runtime. The
/// three land on the same workers in the same order: the second, the third
/// and the sixth by turns. None takes a turn of the whole list.
#[test]
fn a_demand_a_worker_fails_lands_where_its_decision_landed_it() {
    let places = [0, 1, 2].map(|road| {
        let engine = hosted(preset("round_robin"));
        assert_eq!(first_under(engine), SingleFirst::Place);
        let (list, members) = stating(6, |at| if at % 3 == 0 { HELD + 1 } else { HELD });
        list[4].set_status(WorkerStatus::NotReady);
        let lent = members.lent();
        let word = &engine.members_of(lent).rotation.0;
        let before = word.load(atomic::Ordering::Relaxed);
        let on_runtime = [1, 2, 4, 5].map(|at: usize| worker_id(list[at].as_ref()));
        let admits = |worker: &dyn Worker| on_runtime.contains(&worker_id(worker));
        let held = over(&members, true);
        let ruled = PlaceRequest {
            admits: Some(&admits),
            ..over(&members, false)
        };
        let landed = |_| {
            let placement = match road {
                0 => engine.place(&held),
                1 => single(engine.loaded(), &held, Some(lent), &mut Call::default()),
                _ => engine.place(&ruled),
            };
            place_in(&list, &placement.expect("a placement"))
        };
        let placed: Vec<usize> = (0..20).map(landed).collect();
        let after = word.load(atomic::Ordering::Relaxed);
        assert_eq!(after, before, "road {road}: no turn of the list");
        assert_eq!(engine.faults(), 0, "road {road}");
        placed
    });
    assert_eq!(places[0], places[1], "through the call, and decided");
    assert_eq!(places[0], places[2], "through the call, and held by a rule");
    let turn = [1, 2, 5];
    let first = turn.iter().position(|&at| at == places[0][0]);
    let start = first.expect("a worker on the runtime that is ready");
    let by_turns: Vec<usize> = (0..20).map(|nth| turn[(start + nth) % 3]).collect();
    assert_eq!(places[0], by_turns, "by turns");
}

/// A first attempt held to the workers that meet its demand takes the turn
/// its decision takes, request for request, at every size. Over a list at
/// rest no pass runs for it. Where one kind of worker alone meets the
/// demand and its workers are more than four, the pick turns their set by
/// the key their list keeps. Four workers or fewer are folded from the
/// list's rows, and so are the workers of two kinds that meet the demand.
/// A whole decision held to the same workers folds the key of the rows it
/// kept, so the two turn one rotation. While a worker that meets the
/// demand is not ready the pass picks among the others, as before, and the
/// two still land alike.
///
/// Two engines of the stock rotation's document are each asked the same
/// run of held requests over fresh lists of 4, 6, 8, 17, 64 and 200
/// workers: one through the call, one its decision. Every third worker
/// states another runtime, so 2, 4, 5, 11, 42 and 133 workers meet the
/// demand. In the second layout the workers state two windows by turns,
/// so two kinds are on the runtime. The last worker on the runtime is not
/// ready for a stretch of the run: the list rests, moves and rests again.
#[test]
fn a_held_demands_turn_at_rest_is_its_decisions_at_every_size() {
    let on_runtime = |at: usize| !at.is_multiple_of(3);
    for size in [4, 6, 8, 17, 64, 200] {
        for windows in [1, 2] {
            let stated = |at: usize, facts: &mut FixedFacts| {
                facts.demands.runtime = if on_runtime(at) { HELD } else { HELD + 1 };
                facts.demands.window = 4_096 * (at % windows) as u32;
            };
            let stretch = size + 2..2 * size;
            // Each request's place, and whether a pass picked it.
            let run = |through_call: bool| {
                let engine = hosted(preset("round_robin"));
                let (list, members) = stating_facts(size, stated);
                let lent = members.lent();
                let held = over(&members, true);
                let last = (0..size).rev().find(|&at| on_runtime(at));
                let moved = &list[last.expect("a worker on the runtime")];
                let ask = |turn: usize| {
                    let ready = !stretch.contains(&turn);
                    moved.set_status(if ready {
                        WorkerStatus::Ready
                    } else {
                        WorkerStatus::NotReady
                    });
                    let (passed, placement) = passed_by(|| {
                        if through_call {
                            engine.place(&held)
                        } else {
                            single(engine.loaded(), &held, Some(lent), &mut Call::default())
                        }
                    });
                    let at = place_in(&list, &placement.expect("a placement"));
                    (at, passed.is_some())
                };
                let asked: Vec<(usize, bool)> = (0..3 * size + 7).map(ask).collect();
                assert_eq!(engine.faults(), 0);
                asked
            };
            let case = format!("{size} workers, {windows} kinds on the runtime");
            let picked = run(true);
            let (places, passes): (Vec<usize>, Vec<bool>) = picked.into_iter().unzip();
            assert!(places.iter().all(|&at| on_runtime(at)), "{case}");
            let moving: Vec<bool> = (0..places.len())
                .map(|turn| stretch.contains(&turn))
                .collect();
            assert_eq!(passes, moving, "{case}: a pass while the list moves");
            let (decided, _): (Vec<usize>, Vec<bool>) = run(false).into_iter().unzip();
            assert_eq!(places, decided, "{case}: through the call, and decided");
        }
    }
}

/// A call held to the workers that meet its request's demand is lent their
/// places by the list where they are one kind's, and keeps a list of its
/// own where they are two kinds'. Under the stock rotation, over a list of
/// four whose first worker states another runtime and whose records stand,
/// the call of a held request is held to the three others. Where those
/// state alike they are the list's second kind: two calls hold the very
/// same places, the list's own. Where they state two windows, each call
/// holds a list of its own.
#[test]
fn a_held_call_is_lent_the_places_of_the_one_kind_that_meets_its_demand() {
    let engine = hosted(preset("round_robin"));
    for (windows, lent_them) in [(1, true), (2, false)] {
        let stated = |at: usize, facts: &mut FixedFacts| {
            facts.demands.runtime = if at == 0 { HELD + 1 } else { HELD };
            facts.demands.window = 4_096 * (at % windows) as u32;
        };
        let (_list, members) = stating_facts(4, stated);
        let lent = members.lent();
        let _ = engine.members_of(lent);
        let held = over(&members, true);
        let hold = || {
            let mut call = Call::default();
            let answer = not_plain(engine.loaded(), &held, Some(lent), &mut call);
            assert!(answer.is_ok(), "{windows} kinds on the runtime");
            assert!(call.held_by_rotation, "{windows} kinds");
            call.admitted.expect("a call held to places")
        };
        let (first, second) = (hold(), hold());
        assert_eq!(first[..], [1, 2, 3], "{windows} kinds");
        assert_eq!(second[..], [1, 2, 3], "{windows} kinds");
        assert_eq!(
            matches!(first, HeldPlaces::Lent(_)),
            lent_them,
            "{windows} kinds"
        );
        let same = ptr::eq(&*first, &*second);
        assert_eq!(same, lent_them, "{windows} kinds: the list's own places");
    }
    assert_eq!(engine.faults(), 0);
}

/// A first attempt whose demand a worker of its list fails is held to the
/// workers that meet it, once the list's records stand, and one pick among
/// them answers it: no request is made. Under the stock rotation, over a
/// list of four whose first worker states another runtime: the list's
/// first held request is made, and its call is held to no place. Its
/// decision makes the list's records. Each of the twelve behind it is
/// shown no header, and its call is held to the places of the three other
/// workers. So it is for one that states a budget, and for one of another
/// model than the list's first, whose place the document is asked. A
/// retry is made, as it was, and its call is held to no place. None of
/// them lands on the first worker. Through the call itself, six more held
/// requests are shown no header.
#[test]
fn a_first_attempt_is_held_and_picked_among_the_workers_that_meet_its_demand() {
    let engine = preset_showing("round_robin");
    assert_eq!(first_under(engine), SingleFirst::Place);
    let (list, members) = first_on_another();
    let shown = target::Counted::of(&[]);
    let held = shown_over(&members, true, &shown);
    let ask = |request: &PlaceRequest<'_>| {
        let got = asked(engine, request, &shown, &list, &members);
        assert!(matches!(got.landed, Ok(1..=3)), "another runtime: {got:?}");
        (got.made, got.held_to)
    };
    assert_eq!(ask(&held), (true, None), "the list's first request");
    let picked = (false, Some(vec![1, 2, 3]));
    for nth in 0..12 {
        assert_eq!(ask(&held), picked, "request {nth}");
    }
    let budgeted = PlaceRequest {
        budget_micros: u32::MAX,
        made: Default::default(),
        ..held
    };
    assert_eq!(ask(&budgeted), picked, "a budget");
    let other = PlaceRequest {
        model: "another-model",
        made: Default::default(),
        ..held
    };
    assert_eq!(ask(&other), picked, "another model than the list's");
    let retry = PlaceRequest {
        attempt: 1,
        made: Default::default(),
        ..held
    };
    assert_eq!(ask(&retry), (true, None), "a retry");
    for nth in 0..6 {
        let before = shown.every.get();
        let placement = engine.place(&held).expect("a placement");
        assert_ne!(place_in(&list, &placement), 0, "{nth}: another runtime");
        assert_eq!(shown.every.get(), before, "{nth}: no request is made");
    }
    assert_eq!(engine.faults(), 0);
}

/// Under a document that names a source of a routing value, such a
/// request is decided, as it was, and its placement names the value: a
/// pick names none, so no call is held there. Under the stock
/// rotation with a routing value by the request's id, over a list of four
/// whose first worker states another runtime and whose records stand,
/// each of twelve held requests through the call names its id, on a
/// worker that meets the demand. The call of one more is held to no
/// place.
#[test]
fn a_spec_that_names_a_routing_value_keeps_it() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    document.view.routing_key = Some(by_id());
    let engine = hosted(engine_of(&document));
    assert_eq!(first_under(engine), SingleFirst::Place);
    let (list, members) = first_on_another();
    let lent = members.lent();
    let _ = engine.members_of(lent);
    let held = held_with_id(&members);
    for nth in 0..12 {
        let placement = engine.place(&held).expect("a placement");
        assert_ne!(place_in(&list, &placement), 0, "{nth}: another runtime");
        assert_eq!(placement.routing_key, Some("request-1"), "{nth}");
    }
    let mut call = Call::default();
    let decided = not_plain(engine.loaded(), &held, Some(lent), &mut call);
    let named = decided.expect("a placement").routing_key;
    assert_eq!(named, Some("request-1"), "decided");
    assert_eq!(call.admitted.as_deref(), None, "held to no place");
    assert_eq!(engine.faults(), 0);
}

/// Each kind of demand behind a request's runtime holds a first attempt
/// the same way where a worker of the list fails it. Under the stock
/// rotation, the first worker of a list of four fails the demand and the
/// list's records stand: each of nine requests of a kind is one pick, its
/// call held to the places of the three other workers, which take three
/// each.
#[test]
fn each_kind_of_demand_a_worker_fails_is_picked_among_the_rest() {
    let engine = preset_showing("round_robin");
    for (name, demands, meets, fails) in kinds() {
        let stated = |place: usize, facts: &mut FixedFacts| {
            if place == 0 {
                fails(facts);
            } else {
                meets(facts);
            }
        };
        let (list, members) = stating_facts(4, stated);
        let _ = engine.members_of(members.lent());
        let shown = target::Counted::of(&[]);
        let request = PlaceRequest {
            demands,
            ..shown_over(&members, false, &shown)
        };
        let mut shares = [0; 4];
        for nth in 0..9 {
            let got = asked(engine, &request, &shown, &list, &members);
            assert!(!got.made, "{name}, {nth}: no request is made");
            assert_eq!(got.held_to, Some(vec![1, 2, 3]), "{name}, {nth}");
            shares[got.landed.expect("a placement")] += 1;
        }
        assert_eq!(shares, [0, 3, 3, 3], "{name}");
    }
    assert_eq!(engine.faults(), 0);
}

/// The demand holds where no worker that meets it is ready: the request
/// is refused as its decision refuses it, and goes to no worker that fails
/// the demand. Two engines of the stock rotation's document each take a
/// list of four whose first worker states another runtime and is ready,
/// and whose three others are not. Three held requests through the call,
/// and the decisions of three such requests, are answered alike.
#[test]
fn a_demand_holds_where_no_worker_that_meets_it_is_ready() {
    let said = [true, false].map(|through_call| {
        let engine = hosted(preset("round_robin"));
        let (list, members) = first_on_another();
        for worker in &list[1..] {
            worker.set_status(WorkerStatus::NotReady);
        }
        let lent = members.lent();
        let _ = engine.members_of(lent);
        let request = over(&members, true);
        let refused = |_| {
            let answer = if through_call {
                engine.place(&request)
            } else {
                single(engine.loaded(), &request, Some(lent), &mut Call::default())
            };
            answer.expect_err("no worker on the runtime is ready")
        };
        let answers: Vec<Unplaced> = (0..3).map(refused).collect();
        assert_eq!(engine.faults(), 0);
        answers
    });
    assert_eq!(said[0], said[1]);
}

/// A demand that no worker of the list meets is refused by the request's
/// decision, as it was, and takes no turn. Under the stock rotation, over
/// a list of four that states another runtime, a held request through the
/// call and the decision of the same request are answered one shed, with
/// no endpoint, and the list's word stands. The call is held to no place.
#[test]
fn a_demand_no_worker_meets_is_refused_as_it_was() {
    let engine = hosted(preset("round_robin"));
    let (_, members) = stating(4, |_| HELD + 1);
    let lent = members.lent();
    let word = &engine.members_of(lent).rotation.0;
    let before = word.load(atomic::Ordering::Relaxed);
    let request = over(&members, true);
    let through_call = engine
        .place(&request)
        .expect_err("no worker on the runtime");
    let decided = single(engine.loaded(), &request, Some(lent), &mut Call::default());
    assert_eq!(through_call, decided.expect_err("no worker on the runtime"));
    let no_endpoint = matches!(
        through_call,
        Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            ..
        }
    );
    assert!(no_endpoint, "{through_call:?}");
    let mut call = Call::default();
    let by_the_arm = not_plain(engine.loaded(), &request, Some(lent), &mut call);
    assert_eq!(
        by_the_arm.err(),
        Some(through_call),
        "by a call of the case's"
    );
    assert_eq!(call.admitted.as_deref(), None, "held to no place");
    let after = word.load(atomic::Ordering::Relaxed);
    assert_eq!(after, before, "no turn of the list");
    assert_eq!(engine.faults(), 0);
}

/// A request of a place that takes no turns is asked its decision, as it
/// was, with a rotation beside it or with none, and its call is held to
/// no place: no pick would follow a hold. Under `random` and under
/// `passthrough`, and under `random` beside the stock rotation's profile,
/// which no binding names: over a list of four whose first worker states
/// another runtime and whose records stand, each of eight held requests
/// is made, lands on another worker, and leaves its call held to no
/// place.
#[test]
fn a_place_that_takes_no_turns_holds_no_request() {
    fn beside_a_rotation() -> &'static InProcess {
        let mut document = PolicySpec::preset("random").expect("a built-in preset");
        let mut lent = PolicySpec::preset("round_robin").expect("a built-in preset");
        let unbound = lent.profiles.remove("round_robin");
        let unbound = unbound.expect("the preset's profile");
        document.profiles.insert("unbound".into(), unbound);
        showing(document)
    }
    let roads = [
        ("random", preset_showing("random")),
        ("passthrough", preset_showing("passthrough")),
        ("random beside a rotation", beside_a_rotation()),
    ];
    for (road, engine) in roads {
        assert_eq!(first_under(engine), SingleFirst::Place, "{road}");
        let (list, members) = first_on_another();
        let _ = engine.members_of(members.lent());
        let shown = target::Counted::of(&[]);
        let held = shown_over(&members, true, &shown);
        for nth in 0..8 {
            let got = asked(engine, &held, &shown, &list, &members);
            assert!(matches!(got.landed, Ok(1..=3)), "{road}, {nth}: {got:?}");
            assert!(got.made, "{road}, {nth}: decided");
            assert_eq!(got.held_to, None, "{road}, {nth}: held to no place");
        }
        assert_eq!(engine.faults(), 0, "{road}");
    }
}

/// A list keeps the word of its first model's place, and the call reads
/// that word ahead of a hold, whatever model a request is of. A document
/// binds one model to `random` and every other to the rotation. Over a
/// list whose first request was the first model's, a held request of
/// either model is made, as it was, and its call is held to no place: the
/// list's word names no place the rotation picks at. Over a list whose
/// first request was the rotation's, a held request of that model is one
/// pick, its call held to the places of the workers that meet its demand,
/// and one of the first model is made, its call held to none. None lands
/// on the worker of another runtime.
#[test]
fn a_lists_kept_word_says_whether_a_hold_follows() {
    let text = r#"{
      "apiVersion": "smg.policy/v1",
      "profiles": {
        "draws": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "random" },
        "turns": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "round-robin" }
      },
      "bindings": [
        { "match": { "model": "drawn" }, "profile": "draws" },
        { "match": { "model": "*" }, "profile": "turns" }
      ]
    }"#;
    let engine = showing(serde_json::from_str(text).expect("a policy document"));
    assert_eq!(first_under(engine), SingleFirst::Place);
    for first_is_drawn in [true, false] {
        let (list, members) = first_on_another();
        let shown = target::Counted::of(&[]);
        let turned = shown_over(&members, true, &shown);
        let drawn = PlaceRequest {
            model: "drawn",
            made: Default::default(),
            ..turned
        };
        // The list's first request, a plain one, has the list keep the
        // word of its model's place.
        let plain = shown_over(&members, false, &shown);
        let first = if first_is_drawn {
            PlaceRequest {
                model: "drawn",
                ..plain
            }
        } else {
            plain
        };
        let _ = engine.place(&first).expect("a placement");
        let ask = |request: &PlaceRequest<'_>| {
            let got = asked(engine, request, &shown, &list, &members);
            assert!(matches!(got.landed, Ok(1..=3)), "another runtime: {got:?}");
            (got.made, got.held_to)
        };
        let decided = (true, None);
        let of_the_rotation = if first_is_drawn {
            (true, None)
        } else {
            (false, Some(vec![1, 2, 3]))
        };
        for nth in 0..6 {
            assert_eq!(ask(&drawn), decided, "{first_is_drawn}, {nth}: drawn");
            assert_eq!(ask(&turned), of_the_rotation, "{first_is_drawn}, {nth}");
        }
    }
    assert_eq!(engine.faults(), 0);
}

/// A document that asks more of a pick than its place has a decision asked
/// first, and such a request is decided under it, as it was. So the call
/// holds a first attempt under no document whose pass would note the pick
/// with a lease, or count it toward a sample. Under the stock rotation
/// with a sample kept and a routing value by the request's id, over a list
/// of four whose first worker states another runtime and whose records
/// stand, each of nine held requests is decided: it names its id, and the
/// three other workers take three each.
#[test]
fn a_document_that_asks_more_of_a_pick_decides_such_a_request() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    document.explain.sample = 1;
    document.view.routing_key = Some(by_id());
    let engine = hosted(engine_of(&document));
    assert_eq!(first_under(engine), SingleFirst::Decision);
    let (list, members) = first_on_another();
    let _ = engine.members_of(members.lent());
    let held = held_with_id(&members);
    let mut shares = [0; 4];
    for nth in 0..9 {
        let placement = engine.place(&held).expect("a placement");
        let named = placement.routing_key;
        assert_eq!(named, Some("request-1"), "{nth}: decided");
        shares[place_in(&list, &placement)] += 1;
    }
    assert_eq!(shares, [0, 3, 3, 3]);
    assert_eq!(engine.faults(), 0);
}
