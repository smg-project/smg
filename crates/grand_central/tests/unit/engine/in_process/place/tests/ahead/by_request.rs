//! When request matching is the only obstacle to one pick per single place,
//! `picked_by_request` can select a plain request's binding without making the request.
//! The caller still sees `InTheWay::RequestMatch`.

use super::{
    super::bare::{of_tokens, stated},
    *,
};
use crate::engine::{decision::BINDING, framework::InTheWay};

/// At eight tokens or more, `long` takes precedence over the preset's binding.
fn by_size(short: &str, long: &str) -> PolicySpec {
    let mut document = PolicySpec::preset(short).expect("a built-in preset");
    document.generation = 1;
    let other = PolicySpec::preset(long).expect("a built-in preset");
    let other = other.profiles.into_values().next();
    let other = other.expect("the preset's profile");
    document.profiles.insert("long".into(), other);
    let mut binding = document.bindings[0].clone();
    binding.matcher.prompt_tokens = serde_json::from_str(r#"{"min":8}"#).ok();
    assert!(binding.matcher.prompt_tokens.is_some(), "the size parses");
    binding.profile = Some("long".into());
    document.bindings.insert(0, binding);
    document
}

/// Only `long` uses [`ByTurn`], so the budgets count its whole decisions alone.
fn turning(hears: EventSet) -> (&'static InProcess, Budgets) {
    turning_at(hears, false)
}

fn turning_at(hears: EventSet, panics: bool) -> (&'static InProcess, Budgets) {
    let budgets = Budgets::default();
    let told = Arc::clone(&budgets);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("by-turn", move || {
        Box::new(ByTurn {
            hears,
            panics,
            slow: false,
            budgets: Arc::clone(&told),
        })
    });
    added.expect("a free name");
    let mut document = by_size("passthrough", "random");
    let long = document.profiles.get_mut("long");
    long.expect("the second profile").pick = "by-turn".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (hosted(engine), budgets)
}

fn asked_first(engine: &InProcess) -> (SingleFirst, bool) {
    let in_force = engine.in_force();
    (in_force.single_first, in_force.first_ask.picked_by_request)
}

fn unready() -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: None,
    }
}

#[test]
fn a_document_picked_but_for_its_match_asks_the_place_under_a_requests_binding() {
    let asked_under = |document: &PolicySpec| asked_first(&engine_of(document));
    for name in ["round_robin", "random", "passthrough"] {
        let stock = PolicySpec::preset(name).expect("a built-in preset");
        assert_eq!(asked_under(&stock), (SingleFirst::Place, false), "{name}");
        let document = by_size(name, "round_robin");
        assert_eq!(asked_under(&document), (SingleFirst::Place, true), "{name}");
        assert_eq!(
            engine_of(&document).spec().place_for(MODEL, Phase::Single),
            Place::NotAlone {
                profile: "long",
                in_the_way: InTheWay::RequestMatch
            },
            "{name}: a caller's answer stands"
        );
    }

    let decided = (SingleFirst::Decision, false);
    for profile in ["long", "passthrough"] {
        let mut scored = by_size("passthrough", "round_robin");
        let own = scored.profiles.get_mut(profile);
        let own = own.expect("a profile of the document");
        own.score.push("least-requests".into());
        own.pick = "best".into();
        assert_eq!(asked_under(&scored), decided, "{profile} scores");
    }
    // Mixing a draw and a pick rules out both shortcuts.
    let drawn = by_size("passthrough", "power_of_two");
    assert_eq!(asked_under(&drawn), decided, "a drawn place");
    // View headers no longer disable early picks; bindings read headers on demand.
    let mut shown = by_size("passthrough", "round_robin");
    shown.view.headers = vec!["x-team".to_owned()];
    assert_eq!(
        asked_under(&shown),
        (SingleFirst::Place, true),
        "a header in the view"
    );
    let mut sampled = by_size("passthrough", "round_robin");
    sampled.explain.sample = 1;
    assert_eq!(asked_under(&sampled), decided, "a sample kept");
    let (hearing, _) = turning(EventSet::LEASE);
    assert_eq!(asked_first(hearing), decided, "a stage's word");
    let (silent, _) = turning(EventSet::NONE);
    assert_eq!(asked_first(silent), (SingleFirst::Place, true));

    // With binding-specific keys, a session rule on either binding needs lease events.
    // A request stating its key belongs to that rule, so the first ask is a key or a decision.
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let hosted_by_binding = |document: &PolicySpec| {
        let spec = AppliedSpec::validate_in(document, &by_binding, &[]);
        hosted(InProcess::new(spec.expect("the catalog takes the key")))
    };
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    for at in [0, 1] {
        let mut ruled = by_size("passthrough", "round_robin");
        ruled.view.headers.clone_from(&manual.view.headers);
        ruled.set_rule(at, manual.rule(0).cloned());
        assert!(ruled.bindings[at].sessions.is_some(), "the preset's rule");
        let (first, picked) = asked_first(hosted_by_binding(&ruled));
        assert!(!picked, "a rule on binding {at}");
        assert_ne!(first, SingleFirst::Place, "a rule on binding {at}");
    }
    // A pick alone cannot return the routing value a made request would name.
    let mut keyed = by_size("passthrough", "round_robin");
    keyed.view.routing_key = Some(RoutingKeySpec {
        sources: vec![KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    });
    let engine = hosted_by_binding(&keyed);
    assert_eq!(asked_first(engine), decided, "a source of a routing value");
    let members = PublishedList::new(pool(4));
    let request = stated(&members, Prompt::NONE);
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(placement.profile, "passthrough");
    assert!(
        placement.routing_key.is_some(),
        "the request's key is named"
    );
}

/// With multiple workers, the sequence distinguishes the bindings even without the label.
#[test]
fn a_plain_request_beside_a_request_field_is_picked_under_the_binding_it_finds() {
    let (engine, budgets) = turning(EventSet::NONE);
    assert_eq!(asked_first(engine), (SingleFirst::Place, true));
    let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
    let before = ids();
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    for size in [1, 2, 3, 8, 64] {
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let word = &engine.members_of(members.lent()).rotation.0;
        word.store(5, atomic::Ordering::Relaxed);
        for turn in 0..2 * size {
            let request = stated(&members, of_tokens(&long));
            let placement = engine.place(&request).expect("a placement");
            assert_eq!(placement.profile, "long", "{size} workers");
            assert!(!placement.owes_events() && placement.decode.is_none());
            assert!(placement.routing_key.is_none(), "no routing value");
            let at = place_in(&list, &placement);
            assert_eq!(at, (5 + turn) % size, "its list's turn");
        }
        for prompt in [of_tokens(&short), Prompt::NONE] {
            for _ in 0..4 {
                let request = stated(&members, prompt);
                let placement = engine.place(&request).expect("a placement");
                assert_eq!(placement.profile, "passthrough", "{size} workers");
                let at = place_in(&list, &placement);
                assert_eq!(at, 0, "its list's first worker");
            }
        }
        let stepped = word.load(atomic::Ordering::Relaxed) as usize;
        assert_eq!(stepped, 5 + 2 * size, "a turn a request of `long`");
    }
    assert_eq!(budgets.lock().len(), 0, "no whole decision");
    assert_eq!(ids(), before, "no lease takes an id");
}

/// Both paths must advance the list once per rotation request. An unready turn
/// falls back to the passing workers' rotation, or sheds if none pass.
#[test]
fn the_places_picked_under_a_requests_binding_are_the_places_its_decisions_answer() {
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    let pickers = ["round_robin", "passthrough"];
    let pairings = pickers
        .into_iter()
        .flat_map(|first| pickers.map(|second| (first, second)));
    for (under_short, under_long) in pairings {
        let document = by_size(under_short, under_long);
        let of_long = |asked: usize| asked % 3 != 2;
        let turns = |asked: usize| {
            let picker = if of_long(asked) {
                under_long
            } else {
                under_short
            };
            picker == "round_robin"
        };
        for size in [1_usize, 2, 3, 8, 64] {
            let asks = 3 * size + 7;
            for out in [None, Some(0), Some(size / 2), Some(size - 1)] {
                let what = format!("{under_short} and {under_long}, {size} workers, out {out:?}");
                let roads = [0, 1].map(|_| hosted(engine_of(&document)));
                let lists = [pool(size), pool(size)];
                let members = lists.each_ref().map(|list| {
                    if let Some(out) = out {
                        list[out].set_status(WorkerStatus::NotReady);
                    }
                    PublishedList::new(Arc::clone(list))
                });
                let mut placed = [Vec::new(), Vec::new()];
                for (road, engine) in roads.iter().enumerate() {
                    assert_eq!(asked_first(engine), (SingleFirst::Place, true));
                    let lent = members[road].lent();
                    let word = &engine.members_of(lent).rotation.0;
                    word.store(5, atomic::Ordering::Relaxed);
                    for asked in 0..asks {
                        let tokens = if of_long(asked) {
                            &long[..]
                        } else {
                            &short[..]
                        };
                        let request = stated(&members[road], of_tokens(tokens));
                        let placement = if road == 0 {
                            engine.place(&request)
                        } else {
                            single(engine.loaded(), &request, Some(lent), &mut Call::default())
                        };
                        let at = placement.map(|placement| {
                            (placement.profile, place_in(&lists[road], &placement))
                        });
                        placed[road].push(at);
                    }
                    let stepped = word.load(atomic::Ordering::Relaxed) as usize;
                    let turned = (0..asks).filter(|&asked| turns(asked)).count();
                    assert_eq!(stepped, 5 + turned, "{what}, road {road}: the list's word");
                }
                assert_eq!(placed[0], placed[1], "{what}");
                let on_out = |at: &Result<(&str, usize), Unplaced>| {
                    at.as_ref().is_ok_and(|&(_, at)| Some(at) == out)
                };
                assert!(
                    !placed[0].iter().any(on_out),
                    "{what}: a worker that is not ready"
                );
                if out.is_none() {
                    let mut word = 5;
                    let in_order = (0..asks).map(|asked| {
                        let profile = if of_long(asked) { "long" } else { under_short };
                        if !turns(asked) {
                            return Ok((profile, 0));
                        }
                        let place = word % size;
                        word += 1;
                        Ok((profile, place))
                    });
                    let in_order: Vec<Result<(&str, usize), Unplaced>> = in_order.collect();
                    assert_eq!(placed[0], in_order, "{what}");
                }
            }
        }
    }
}

#[test]
fn a_draw_under_a_requests_binding_takes_every_worker_that_passes_and_no_other() {
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    let engine = hosted(engine_of(&by_size("random", "random")));
    assert_eq!(asked_first(engine), (SingleFirst::Place, true));
    for size in [2_usize, 3, 8, 64] {
        let list = pool(size);
        let out = size / 2;
        list[out].set_status(WorkerStatus::NotReady);
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        let ready: BTreeSet<usize> = (0..size).filter(|&at| at != out).collect();
        for (tokens, profile) in [(&long[..], "long"), (&short[..], "random")] {
            for ahead in [true, false] {
                let mut drawn = BTreeSet::new();
                for _ in 0..40 * size {
                    let request = stated(&members, of_tokens(tokens));
                    let placement = if ahead {
                        engine.place(&request)
                    } else {
                        single(engine.loaded(), &request, Some(lent), &mut Call::default())
                    };
                    let placement = placement.expect("a placement");
                    assert_eq!(placement.profile, profile, "{size} workers");
                    drawn.insert(place_in(&list, &placement));
                }
                assert_eq!(drawn, ready, "{profile}, {size} workers, ahead: {ahead}");
            }
        }
    }
}

/// A ruled request skips the pick ahead of its maker. A retry needs a list word
/// to pick alone, which this model lacks because its binding depends on request facts.
#[test]
fn a_request_with_a_rule_or_a_retry_beside_a_request_field_is_made() {
    let (engine, budgets) = turning(EventSet::NONE);
    assert_eq!(asked_first(engine), (SingleFirst::Place, true));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let long = [7_u32; 8];
    let only = worker_id(list[6].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) == only;
    let tried: Vec<WorkerId> = list
        .iter()
        .map(|worker| worker_id(worker.as_ref()))
        .filter(|&id| id != only)
        .collect();
    let made = || budgets.lock().len();
    for _ in 0..16 {
        let before = made();
        let ruled = PlaceRequest {
            admits: Some(&admits),
            ..stated(&members, of_tokens(&long))
        };
        let placement = engine.place(&ruled).expect("a placement");
        let placed = (placement.id(), placement.profile);
        assert_eq!(placed, (only, "long"), "the rule's one worker");
        assert!(made() > before, "a request that states a rule is made");
        let before = made();
        let retried = PlaceRequest {
            attempt: 1,
            tried: &tried,
            ..stated(&members, of_tokens(&long))
        };
        let placement = engine.place(&retried).expect("a placement");
        let placed = (placement.id(), placement.profile);
        assert_eq!(placed, (only, "long"), "the one worker not tried");
        assert!(made() > before, "a retry is made");
    }
}

/// On a miss round robin returns its turn for the decision to draw. Once workers are
/// ready again, the next request must start at the resulting turn.
#[test]
fn a_pick_under_a_requests_binding_that_keeps_nobody_is_asked_its_decision() {
    let document = by_size("passthrough", "round_robin");
    let long = [7_u32; 8];
    let mut said = Vec::new();
    for ahead in [true, false] {
        let engine = hosted(engine_of(&document));
        let list = pool(3);
        for worker in list.iter() {
            worker.set_status(WorkerStatus::NotReady);
        }
        let members = PublishedList::new(Arc::clone(&list));
        let lent = members.lent();
        let word = &engine.members_of(lent).rotation.0;
        word.store(20, atomic::Ordering::Relaxed);
        let asked_once = || {
            let request = stated(&members, of_tokens(&long));
            let placement = if ahead {
                engine.place(&request)
            } else {
                single(engine.loaded(), &request, Some(lent), &mut Call::default())
            };
            placement.map(|placement| place_in(&list, &placement))
        };
        for asked in 1..=3 {
            said.push(asked_once().expect_err("no worker is ready"));
            let stepped = word.load(atomic::Ordering::Relaxed);
            assert_eq!(stepped, 20 + asked, "one turn a request");
        }
        assert_eq!(engine.faults(), 0);
        for worker in list.iter() {
            worker.set_status(WorkerStatus::Ready);
        }
        assert_eq!(asked_once(), Ok(2), "the turn the word stands at");
    }
    assert_eq!(said, vec![unready(); 6]);
}

#[test]
fn a_pick_under_a_requests_binding_that_panics_costs_its_request_alone() {
    let faulted = Some(Unplaced::Refused(DecisionRefused::Faulted));
    let (engine, budgets) = turning_at(EventSet::NONE, true);
    assert_eq!(asked_first(engine), (SingleFirst::Place, true));
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    for fault in 1..=2 {
        let request = stated(&members, of_tokens(&long));
        assert_eq!(engine.place(&request).err(), faulted);
        assert_eq!(engine.faults(), fault);
        let request = stated(&members, of_tokens(&short));
        let placement = engine.place(&request).expect("a placement");
        let placed = (placement.profile, place_in(&list, &placement));
        assert_eq!(placed, ("passthrough", 0), "its list's first worker");
        assert_eq!(engine.faults(), fault, "a pick that keeps its worker");
    }
    assert_eq!(budgets.lock().len(), 0, "no decision behind a fault");
}

/// If the list's word yields no worker, go straight to the decision without a second
/// pick by request facts.
#[test]
fn a_model_one_binding_takes_whole_is_picked_by_its_lists_word() {
    let mut document = by_size("round_robin", "passthrough");
    "other-*".clone_into(&mut document.bindings[0].matcher.model);
    let engine = hosted(engine_of(&document));
    assert_eq!(asked_first(engine), (SingleFirst::Place, true));
    assert!(alone_under(engine), "one pick decides this model's place");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let word = &engine.members_of(members.lent()).rotation.0;
    word.store(8, atomic::Ordering::Relaxed);
    let long = [7_u32; 8];
    for turn in 0..8 {
        let request = stated(&members, of_tokens(&long));
        let placement = engine.place(&request).expect("a placement");
        let placed = (placement.profile, place_in(&list, &placement));
        assert_eq!(placed, ("round_robin", turn % 4), "the word's pick");
    }
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let refused = engine.place(&stated(&members, of_tokens(&long)));
    assert_eq!(refused.err(), Some(unready()));
    let stepped = word.load(atomic::Ordering::Relaxed);
    assert_eq!(stepped, 17, "one turn, by the decision behind the pick");
}

/// If no binding matches the prompt or none covers the model, the decision declines.
#[test]
fn a_request_no_binding_takes_is_declined_as_under_any_document() {
    let mut untaken = by_size("passthrough", "round_robin");
    "other-*".clone_into(&mut untaken.bindings[1].matcher.model);
    let mut unnamed = untaken.clone();
    "other-*".clone_into(&mut unnamed.bindings[0].matcher.model);
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    for (document, tokens) in [(&untaken, &short[..]), (&unnamed, &long[..])] {
        let engine = hosted(engine_of(document));
        assert_eq!(asked_first(engine), (SingleFirst::Place, true));
        let members = PublishedList::new(pool(8));
        let request = stated(&members, of_tokens(tokens));
        let refused = engine.place(&request).err();
        let Some(Unplaced::Shed {
            reason, emptied_by, ..
        }) = refused
        else {
            panic!("a shed: {refused:?}");
        };
        assert_eq!((reason, emptied_by), (ShedReason::PolicyDeclined, BINDING));
    }
    let engine = hosted(engine_of(&untaken));
    let members = PublishedList::new(pool(8));
    let placed = engine.place(&stated(&members, of_tokens(&long)));
    assert_eq!(placed.expect("a placement").profile, "long");
}
