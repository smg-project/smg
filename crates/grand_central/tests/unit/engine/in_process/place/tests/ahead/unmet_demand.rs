use super::{
    met_demand::{kinds, over, stating, stating_facts, HELD},
    *,
};
use crate::engine::{in_process::place::single::not_plain, records::HeldPlaces};

/// No stage reads this header. Building a request reads it, but a direct pick skips it.
const SHOWN: &str = "x-shown";

fn showing(mut document: PolicySpec) -> &'static InProcess {
    document.generation = 1;
    document.view.headers.push(SHOWN.to_owned());
    hosted(engine_of(&document))
}

fn preset_showing(name: &str) -> &'static InProcess {
    showing(PolicySpec::preset(name).expect("a built-in preset"))
}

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

#[derive(Debug)]
struct Asked {
    landed: Result<usize, Unplaced>,
    made: bool,
    held_to: Option<Vec<u32>>,
}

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

fn first_on_another() -> (Arc<[Arc<dyn Worker>]>, PublishedList) {
    stating(4, |at| if at == 0 { HELD + 1 } else { HELD })
}

fn held_with_id(members: &PublishedList) -> PlaceRequest<'_> {
    PlaceRequest {
        request_id: Some("request-1"),
        ..over(members, true)
    }
}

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

#[test]
fn a_held_call_is_lent_the_places_of_the_kinds_that_meet_its_demand() {
    let engine = hosted(preset("round_robin"));
    for windows in [1, 2, 3] {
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
        assert!(
            matches!(first, HeldPlaces::Lent(_)),
            "{windows} kinds must lend cached places"
        );
        assert!(
            ptr::eq(&*first, &*second),
            "{windows} kinds: the list's own places"
        );
    }
    assert_eq!(engine.faults(), 0);
}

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

#[test]
fn cold_multi_window_placement_borrows_cached_places_without_row_visits_or_buffer_fills() {
    use crate::engine::{in_process::single::take_meeting_fills, records::PoolRecords};

    let mut ch = PolicySpec::preset("consistent_hashing").expect("consistent_hashing preset");
    ch.generation = 1;
    ch.view.routing_key = Some(by_id());
    let engines = [
        ("round-robin", hosted(preset("round_robin"))),
        ("consistent-hash", hosted(engine_of(&ch))),
    ];
    let demands_12k = Demands {
        runtime: HELD,
        input_window: 12_000,
        ..Demands::default()
    };

    for (name, engine) in engines {
        for (phase, narrow) in [("initial", 8_192_u32), ("after_refresh", 10_000_u32)] {
            let windows = [narrow, 16_384, 32_768, narrow, 16_384, 32_768];
            let (list, members) = stating_facts(windows.len(), |at, facts| {
                facts.demands.runtime = HELD;
                facts.demands.window = windows[at];
            });
            let req = PlaceRequest {
                request_id: Some("cold-12k"),
                demands: demands_12k,
                ..over(&members, false)
            };

            let _ = PoolRecords::take_row_visits();
            let _ = take_meeting_fills();
            let first = engine.place(&req).expect("cold 12K placement");
            assert!(
                matches!(place_in(&list, &first), 1 | 2 | 4 | 5),
                "{name}/{phase}: narrow worker must stay ineligible"
            );
            assert_eq!(
                PoolRecords::take_row_visits(),
                0,
                "{name}/{phase}: cold 12K placement must not run keep_several on the request path"
            );
            assert_eq!(
                take_meeting_fills(),
                0,
                "{name}/{phase}: cold 12K placement must borrow cached places without copying into MEETING"
            );

            for nth in 0..4 {
                let id = format!("warm-12k-{nth}");
                let next = PlaceRequest {
                    request_id: Some(&id),
                    made: Default::default(),
                    ..req
                };
                let placed = engine.place(&next).expect("warm 12K placement");
                assert!(
                    matches!(place_in(&list, &placed), 1 | 2 | 4 | 5),
                    "{name}/{phase}/{nth}: narrow worker must stay ineligible"
                );
            }
            assert_eq!(
                PoolRecords::take_row_visits(),
                0,
                "{name}/{phase}: repeated 12K placements must not run keep_several"
            );
            assert_eq!(
                take_meeting_fills(),
                0,
                "{name}/{phase}: repeated 12K placements must not copy into MEETING"
            );
        }
        assert_eq!(engine.faults(), 0, "{name}");
    }
}
