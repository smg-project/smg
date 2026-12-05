//! The cases of a single request's place picked under the binding the
//! request's own facts find ([`picked_by_request`]), in a document a
//! binding of which matches by a fact of the request: which documents ask
//! that pick, that a plain request is picked under the binding it finds
//! with no request made, that the places are the ones its decisions answer,
//! in their order, which requests are asked their decision as under any
//! document, and that a decision behind the pick is lent what the pick's
//! lookup answered.

use super::{
    super::bare::{of_tokens, stated},
    *,
};
use crate::engine::{
    decision::BINDING,
    framework::{Engine, InTheWay},
};

/// The preset `short` with a second profile, `long`, under a binding ahead
/// of the preset's own that asks a prompt of eight tokens or more. `long`
/// is the profile of the preset `long`: where one pick decides each of the
/// two presets, it decides every single place of the document but for that
/// match.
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

/// [`by_size`] of `passthrough` where `long` picks by [`ByTurn`], which
/// takes `hears` of a lease's words: the engine of it, and the budget each
/// whole decision of `long` was given. A pick alone of that picker steps
/// its list's word and notes nothing.
fn turning(hears: EventSet) -> (&'static InProcess, Budgets) {
    turning_at(hears, false)
}

/// [`turning`] with a picker whose pick alone panics where `panics`
/// ([`ByTurn::panics`]).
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

/// What the document in force on `engine` has a single request over a list
/// asked first, and whether its pick is under the binding a request finds.
fn asked_first(engine: &InProcess) -> (SingleFirst, bool) {
    let in_force = engine.in_force();
    (in_force.single_first, in_force.picked_by_request)
}

/// What a request is answered where no worker of its list is ready.
fn unready() -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: None,
    }
}

/// A document a binding of which matches by a fact of the request asks a
/// single request's place first too, where one pick decides every single
/// place but for its match: one bit beside the document's word says the
/// pick is under the binding a request's own facts find. A document that
/// states no request field leaves the bit unset. Each test of the bit has
/// a document it alone turns: a place one pick does not decide, under
/// either binding, a place that is drawn, a header in the view, a sample
/// kept, a stage that takes a word of a lease, a sessions rule on either
/// binding and a source of a routing value. No answer a caller reads of
/// the place turns: it is named the match, as before.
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
    // A place that is drawn beside a place that is picked: neither word of
    // the document holds.
    let drawn = by_size("passthrough", "power_of_two");
    assert_eq!(asked_under(&drawn), decided, "a drawn place");
    // A header the view shows: the facts that find a binding would take a
    // list of headers made.
    let mut shown = by_size("passthrough", "round_robin");
    shown.view.headers = vec!["x-team".to_owned()];
    assert_eq!(asked_under(&shown), decided, "a header in the view");
    let mut sampled = by_size("passthrough", "round_robin");
    sampled.explain.sample = 1;
    assert_eq!(asked_under(&sampled), decided, "a sample kept");
    let (hearing, _) = turning(EventSet::LEASE);
    assert_eq!(asked_first(hearing), decided, "a stage's word");
    let (silent, _) = turning(EventSet::NONE);
    assert_eq!(asked_first(silent), (SingleFirst::Place, true));

    // A rule's place beside a matched place, and a rule on the matched
    // place, over a catalog that says its host keys a request by the
    // binding that takes it: the session table takes a word of a lease,
    // and a request that states the rule's key is the rule's. The bit
    // is unset and no place is asked first. What such a document asks
    // first is its rule's word's to say: a decision, or the key.
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let hosted_by_binding = |document: &PolicySpec| {
        let spec = AppliedSpec::validate_in(document, &by_binding, &[]);
        hosted(InProcess::new(spec.expect("the catalog takes the key")))
    };
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    for at in [0, 1] {
        let mut ruled = by_size("passthrough", "round_robin");
        ruled.view.headers.clone_from(&manual.view.headers);
        let rule = &manual.bindings[0].sessions;
        ruled.bindings[at].sessions.clone_from(rule);
        assert!(ruled.bindings[at].sessions.is_some(), "the preset's rule");
        let (first, picked) = asked_first(hosted_by_binding(&ruled));
        assert!(!picked, "a rule on binding {at}");
        assert_ne!(first, SingleFirst::Place, "a rule on binding {at}");
    }
    // A source of a routing value, the request's own id: a request made
    // states its key and its placement names it, and a pick names none.
    let mut keyed = by_size("passthrough", "round_robin");
    keyed.bindings[1].routing_key = Some(RoutingKeySpec {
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

/// Under such a document the call picks a plain request under the binding
/// its own facts find, with no request made: a prompt of eight tokens
/// under `long`, a shorter one and none under the preset's own profile.
/// What a placement shows parts the two bindings. Its profile's name is
/// one. Its worker is another: `long` takes its list's turns, a worker
/// each, and the preset's profile names its list's first worker each
/// time. So a request picked under the other binding fails here. The
/// placement owes nothing and names no routing value, no whole decision is
/// made, and no lease takes an id.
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

/// The places picked under a request's binding are the places the
/// requests' decisions answer, in their order. Two engines of one document
/// start their lists at the same turn. One is asked through the call,
/// which picks under the binding a request finds, and one is asked a
/// decision at once, which makes each request. Requests of the two
/// bindings, interleaved, land on the same workers in the same order by
/// either road: under each pairing of the rotation and the picker of a
/// list's order, over lists of 1, 2, 3, 8 and 64 workers, each with every
/// worker ready and with one that is not. Each road leaves a list's word
/// one turn on for each request of a rotation.
///
/// Where every worker is ready the order is stated here too: a request of
/// a rotation takes its list's next turn, and one of the list's order its
/// first worker. A turn that lands on the worker that is not ready is left
/// to the rotation of the workers that pass, by either road, and a list no
/// worker of which passes sheds its request by either.
#[test]
fn the_places_picked_under_a_requests_binding_are_the_places_its_decisions_answer() {
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    let pickers = ["round_robin", "passthrough"];
    let pairings = pickers
        .into_iter()
        .flat_map(|first| pickers.map(|second| (first, second)));
    for (under_short, under_long) in pairings {
        let document = by_size(under_short, under_long);
        // Two requests of `long`, then one of the preset's own profile.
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

/// Under `random` a request picked under its binding is drawn among the
/// workers that pass, as its decision draws it. Over lists of 2, 3, 8 and
/// 64 workers one of which is not ready, the requests of each binding land
/// on every worker that is ready and on no other, asked through the call
/// and asked a decision at once. A pick draws by its thread and a decision
/// by a seed of its own: the two roads keep one rule and no one order.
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

/// A request that states a route's rule, and a retry, are made under such
/// a document as under any: the call asks neither a pick ahead of its
/// maker. The rule takes one worker of eight and the retry has tried the
/// seven others, so each lands on that worker, under the binding its
/// facts find, and each is given a whole decision.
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
    // The whole decisions of `long` so far.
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

/// A plain request whose pick under its binding keeps nobody is asked its
/// first decision behind that pick, as under any document. Over a list no
/// worker of which is ready the request is answered its decision's shed,
/// through the call and by a decision asked at once on a second engine of
/// the document, and each road leaves the list's word one turn on a
/// request: the pick hands its turn back, and the decision behind it
/// draws the turn. The turn handed back is the next request's: once the
/// workers are ready again, a request lands where the word then stands,
/// by either road.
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
        // Three requests left the word at 23: the next turn of three.
        assert_eq!(asked_once(), Ok(2), "the turn the word stands at");
    }
    assert_eq!(said, vec![unready(); 6]);
}

/// The pick under a request's binding runs under the engine's catch, as
/// the pick of a list's word does. A picker that panics there costs its
/// request alone: the request is answered a fault, the fault is counted
/// and no decision is made behind it. A request the other binding takes
/// is picked all the same, between two faults too.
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

/// A model one binding takes whole keeps its list's word under such a
/// document: its request is picked by that word, as under any document
/// that asks a place first. Where that pick keeps nobody the request is
/// asked its decision behind it, and no second pick by its facts: the
/// list's word is left one turn on.
#[test]
fn a_model_one_binding_takes_whole_is_picked_by_its_lists_word() {
    // The binding that asks a size names another model alone: this
    // model's requests are the preset's own binding's, whole.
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

/// A request no binding takes, and one of a model no binding names, are
/// asked their decision under such a document as under any: the call
/// declines each under the binding's name. A request the one binding that
/// names its model takes is picked under it.
#[test]
fn a_request_no_binding_takes_is_declined_as_under_any_document() {
    // The preset's own binding names another model: a shorter prompt of
    // this one finds no binding.
    let mut untaken = by_size("passthrough", "round_robin");
    "other-*".clone_into(&mut untaken.bindings[1].matcher.model);
    // Both bindings name another model: no request of this one finds one.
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

/// The decision behind a pick under a request's binding is lent what the
/// pick's lookup answered: it takes its binding, or learns that none takes
/// its request, by the calling thread's word, and runs no lookup of its
/// own. So it is behind a pick that keeps nobody and for a request no
/// binding takes. The same request asked its decision at once, with no
/// pick ahead of it, runs the lookup itself, as before.
#[test]
fn the_decision_behind_a_pick_under_a_requests_binding_is_lent_its_binding() {
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    let engine = hosted(engine_of(&by_size("passthrough", "round_robin")));
    assert_eq!(asked_first(engine), (SingleFirst::Place, true));
    let list = pool(3);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = stated(&members, of_tokens(&long));
    Engine::resolved_how();
    assert_eq!(engine.place(&request).err(), Some(unready()));
    let (lent, found) = Engine::resolved_how();
    assert!(lent >= 1 && found == 0, "by the word: {lent} and {found}");
    let own = Some(members.lent());
    let at_once = single(engine.loaded(), &request, own, &mut Call::default());
    assert_eq!(at_once.err(), Some(unready()));
    let (lent, found) = Engine::resolved_how();
    assert!(lent == 0 && found >= 1, "own lookup: {lent} and {found}");

    // The preset's own binding names another model: a shorter prompt of
    // this one finds no binding, and the lookup's miss is lent too.
    let mut untaken = by_size("passthrough", "round_robin");
    "other-*".clone_into(&mut untaken.bindings[1].matcher.model);
    let engine = hosted(engine_of(&untaken));
    let members = PublishedList::new(pool(3));
    let request = stated(&members, of_tokens(&short));
    Engine::resolved_how();
    let refused = engine.place(&request).err();
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = refused
    else {
        panic!("a shed: {refused:?}");
    };
    assert_eq!((reason, emptied_by), (ShedReason::PolicyDeclined, BINDING));
    let (lent, found) = Engine::resolved_how();
    assert!(lent >= 1 && found == 0, "by the word: {lent} and {found}");
}
