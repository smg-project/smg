//! When a plain single request has no route rule, the engine can draw under its matching
//! binding without building the request. If the draw is skipped or finds no worker, the
//! decision uses the same facts and binding.

use super::{super::bare::of_tokens, *};
use crate::engine::{framework::InTheWay, in_process::hold::NoAsker};

/// `Later` declares that it needs only the seed and instant. It favors the later of two rows
/// in these lists. The maximum output token count reveals whether the engine built a request
/// for scoring (64 here) or passed facts with the default (zero).
#[derive(Debug)]
struct Later(Arc<AtomicU32>);

impl Lifecycle for Later {}

impl Scorer for Later {
    fn name(&self) -> &'static str {
        "later"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        rows: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let stated = facts.max_output_tokens;
        self.0.fetch_max(stated, atomic::Ordering::Relaxed);
        for (score, &at) in out.iter_mut().zip(kept) {
            let place = u16::try_from(rows[at as usize].position).unwrap_or(128);
            *score = f32::from(place.min(128)) / 128.0;
        }
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn reads_request(&self) -> bool {
        false
    }
}

/// The profiles can disagree on the same pair at the same seed. Only the prompt match
/// prevents the list from naming a single profile.
fn by_size() -> PolicySpec {
    let mut document = stock();
    let mut long = document.profiles["power_of_two"].clone();
    long.score = vec!["later".into()];
    document.profiles.insert("long".into(), long);
    let mut binding = document.bindings[0].clone();
    binding.matcher.prompt_tokens = serde_json::from_str(r#"{"min":8}"#).ok();
    assert!(binding.matcher.prompt_tokens.is_some(), "the size parses");
    binding.profile = Some("long".into());
    document.bindings.insert(0, binding);
    document
}

/// When all workers are overloaded, lifting the veto distinguishes `long` from the preset.
fn shedding_short() -> PolicySpec {
    let mut document = by_size();
    document.bindings[1].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    document
}

fn catalog() -> (StageRegistry, Arc<AtomicU32>) {
    let noted = Arc::new(AtomicU32::new(0));
    let kept = Arc::clone(&noted);
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("later", move || Box::new(Later(Arc::clone(&kept))));
    added.expect("a free name");
    let added = stages.scorer("beside", || Box::new(Beside { panics: false }));
    added.expect("a free name");
    (stages, noted)
}

fn engine_with(document: &PolicySpec) -> (InProcess, Arc<AtomicU32>) {
    let (stages, noted) = catalog();
    let spec = AppliedSpec::validate_in(document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the scorers"));
    (engine, noted)
}

fn asked_first(engine: &InProcess) -> (SingleFirst, bool) {
    let in_force = engine.in_force();
    (in_force.single_first, in_force.first_ask.drawn_by_request)
}

fn asked_under(document: &PolicySpec) -> (SingleFirst, bool) {
    asked_first(&engine_with(document).0)
}

/// The draw flag requires every single place to qualify apart from the request match.
/// Callers still see `RequestMatch`.
#[test]
fn a_document_drawn_but_for_its_match_asks_the_draw_under_a_requests_binding() {
    assert_eq!(asked_under(&stock()), (SingleFirst::Drawn, false));
    assert_eq!(asked_under(&by_size()), (SingleFirst::Drawn, true));
    let (engine, _) = engine_with(&by_size());
    assert_eq!(
        engine.spec().place_for(MODEL, Phase::Single),
        Place::NotAlone {
            profile: "long",
            in_the_way: InTheWay::RequestMatch
        },
        "a caller's answer stands"
    );

    let decided = (SingleFirst::Decision, false);
    for profile in ["long", "power_of_two"] {
        let mut turns = by_size();
        let own = turns.profiles.get_mut(profile);
        own.expect("a profile of the document").pick = "round-robin".into();
        assert_eq!(asked_under(&turns), decided, "{profile} takes turns");
        let mut read = by_size();
        let own = read.profiles.get_mut(profile);
        let stages = &mut own.expect("a profile of the document").score;
        stages.push("beside".into());
        assert_eq!(asked_under(&read), decided, "{profile} reads the request");
    }
    // View headers no longer disable early draws; bindings read headers on demand.
    let mut shown = by_size();
    shown.view.headers = vec!["x-team".to_owned()];
    assert_eq!(
        asked_under(&shown),
        (SingleFirst::Drawn, true),
        "a header in the view"
    );
    let mut sampled = by_size();
    sampled.explain.sample = 1;
    assert_eq!(asked_under(&sampled), decided, "a sample kept");
    let mut keyed = by_size();
    keyed.view.routing_key = Some(RoutingKeySpec {
        sources: vec![KeySourceSpec {
            header: Some("x-conversation".to_owned()),
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    });
    let by_binding = catalog().0.keying_by_binding();
    let spec = AppliedSpec::validate_in(&keyed, &by_binding, &[]);
    let engine = InProcess::new(spec.expect("the catalog takes the key"));
    assert_eq!(asked_first(&engine), decided, "a source of a routing value");
}

/// Allowing overrides includes even unbound profiles in the single phase's needs.
/// Here `cache_aware` needs holders, ruling out both the list's bare word and the early draw.
#[test]
fn a_document_whose_named_profile_reads_holders_is_asked_its_decision_first() {
    let mut named = by_size();
    let preset = PolicySpec::preset("cache_aware").expect("a built-in preset");
    named.profiles.extend(preset.profiles);
    let naming = catalog().0.naming_profiles();
    let in_engine = |document: &PolicySpec| {
        let spec = AppliedSpec::validate_in(document, &naming, &[]);
        InProcess::new(spec.expect("the catalog takes a name"))
    };
    let drawn = (SingleFirst::Drawn, true);
    assert_eq!(asked_first(&in_engine(&named)), drawn, "locked");

    let allowed = serde_json::from_str(r#""allowed""#);
    named.bindings[1].profile_override = allowed.expect("the word");
    let engine = in_engine(&named);
    let in_force = engine.in_force();
    let word = in_force.spec.engine();
    assert!(
        in_force.owes_sends_alone && word.singles_drawn_by_request(),
        "each single place is drawn but for its match"
    );
    assert!(
        word.needs_for_phase(Phase::Single).affinity,
        "a profile a request may name reads holders"
    );
    assert_eq!(asked_first(&engine), (SingleFirst::Decision, false));
}

/// The send is counted once by rank, size and instant even when a one-worker list needs a decision.
#[test]
fn a_plain_request_beside_a_request_field_is_drawn_under_the_binding_it_finds() {
    let (engine, noted) = engine_with(&shedding_short());
    let engine = hosted(engine);
    assert_eq!(asked_first(engine), (SingleFirst::Drawn, true));
    let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
    let before = ids();
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    let prompts = [
        (of_tokens(&long), "long", 8),
        (of_tokens(&short), "power_of_two", 7),
        (Prompt::NONE, "power_of_two", 0),
    ];
    for size in [1, 2, 3, 8, 64] {
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        for (prompt, profile, tokens) in prompts {
            let mut placed = BTreeSet::new();
            for _ in 0..64 {
                let request = stated(&members, prompt);
                let mut placement = engine.place(&request).expect("a placement");
                assert_eq!(placement.profile, profile, "{size} workers");
                assert!(placement.owes_events(), "the send is owed");
                assert!(placement.routing_key.is_none() && placement.decode.is_none());
                let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
                let at = list.iter().position(taken).expect("a worker of the list");
                placed.insert(at);
                let id = placement.id();
                let (held, sent) = counted(engine, id);
                placement.sent(Side::Single);
                let (now, sends) = counted(engine, id);
                let after = [held[0] + 1, held[1] + tokens];
                assert_eq!([now[0], now[1]], after, "one send, by its size");
                assert_eq!(sends.len(), sent.len() + 1, "by one instant");
                placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
            }
            // In lists of two or three, a seeded tie can pick the first worker. `long` cannot
            // pick that worker from a pair.
            if size == 2 || size == 3 {
                let first = placed.contains(&0);
                assert_eq!(first, profile != "long", "{placed:?} under {profile}");
            }
        }
    }
    assert_eq!(ids(), before, "no lease takes an id");

    let list = pool(8);
    for worker in list.iter() {
        worker.set_overloaded(true);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let lifted = engine.place(&stated(&members, of_tokens(&long)));
    assert_eq!(lifted.expect("the veto lifts").profile, "long");
    let shed = engine.place(&stated(&members, of_tokens(&short)));
    let shed = shed.map(|placement| placement.profile);
    let emptied = matches!(
        shed,
        Err(Unplaced::Shed {
            emptied_by: "not-overloaded",
            ..
        })
    );
    assert!(emptied, "{shed:?}");
    let most = noted.load(atomic::Ordering::Relaxed);
    assert_eq!(most, 0, "no request is made");
}

/// `label` must name the matching profile. Compare the draw with the full request's first
/// target at the same seed and instant, including the lifted veto or the entire refusal.
/// Return the positions placed in `list`.
fn held_by_its_binding(
    engine: &'static InProcess,
    list: &Arc<[Arc<dyn Worker>]>,
    prompt: Prompt<'_>,
    label: &str,
) -> BTreeSet<usize> {
    let members = PublishedList::new(Arc::clone(list));
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let spec = &loaded.document.spec;
    assert!(own.alone(spec, MODEL).is_none(), "no word of the list");
    let request = stated(&members, prompt);
    let call = Call::default();
    let made = Made::asked(loaded, &request, &call);
    let mut placed = BTreeSet::new();
    for seed in 0..64u64 {
        let now = Instant::now();
        let mut facts = RequestFacts {
            seed,
            ..matched_of(&request)
        };
        let (profile, _) = spec.engine().drawn_profile_of(&facts);
        let profile = profile.expect("a binding takes the request");
        assert_eq!(loaded.label_at(profile.0), label);
        let target = loaded.place_drawn(own, profile, &mut facts, now, request.headers);
        let mut whole = loaded.made(&made, true, true);
        whole.facts.seed = seed;
        let mut said = None;
        let decision = loaded.decide_made(
            &made,
            Some(&made),
            NoAsker,
            &mut whole,
            own,
            now,
            &mut said,
            None,
        );
        assert!(said.is_none(), "no shadow");
        let first = picked(&decision).and_then(|pick| {
            let first = pick.targets.first().ok_or(Unplaced::NoWorkers)?;
            Ok((*first, pick.trace.lifted))
        });
        assert_eq!(target, first, "seed {seed}");
        if let Ok((target, _)) = target {
            placed.insert(target.position as usize);
        }
    }
    placed
}

#[test]
fn the_place_drawn_under_a_requests_binding_is_its_decisions_first_target() {
    let engine = hosted(engine_with(&shedding_short()).0);
    assert_eq!(asked_first(engine), (SingleFirst::Drawn, true));
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    let prompts = [
        (of_tokens(&long), "long"),
        (of_tokens(&short), "power_of_two"),
    ];
    for (prompt, label) in prompts {
        let lifts = label == "long";
        for size in [1, 2, 3, 8, 64] {
            let placed = held_by_its_binding(engine, &pool(size), prompt, label);
            assert!(size < 8 || placed.len() > 2, "{placed:?} of {size}");
            if (2..=8).contains(&size) {
                let first = placed.contains(&0);
                assert_eq!(first, !lifts, "{placed:?} of {size} under {label}");
            }
        }
        let list = pool(8);
        list[3].set_overloaded(true);
        let placed = held_by_its_binding(engine, &list, prompt, label);
        let stands = !placed.contains(&3) && !placed.is_empty();
        assert!(stands, "{placed:?} under {label}");
        let list = pool(8);
        for worker in list.iter() {
            worker.set_overloaded(true);
        }
        let placed = held_by_its_binding(engine, &list, prompt, label);
        assert_eq!(placed.is_empty(), !lifts, "{placed:?} under {label}");
        let (ranks, _) = engines(&[4, 4]);
        let placed = held_by_its_binding(engine, &ranks, prompt, label);
        assert!(!placed.is_empty(), "{placed:?} over ranks under {label}");
    }
}

/// With request matching, a route rule or a retry requires building the request here.
/// The matching binding still decides it.
#[test]
fn a_request_with_a_rule_or_a_retry_beside_a_request_field_is_made() {
    let (engine, noted) = engine_with(&by_size());
    let engine = hosted(engine);
    assert_eq!(asked_first(engine), (SingleFirst::Drawn, true));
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
    let made = || noted.swap(0, atomic::Ordering::Relaxed);
    for _ in 0..32 {
        let ruled = PlaceRequest {
            admits: Some(&admits),
            ..stated(&members, of_tokens(&long))
        };
        let placement = engine.place(&ruled).expect("a placement");
        let placed = (placement.id(), placement.profile);
        assert_eq!(placed, (only, "long"), "the rule's one worker");
        assert_eq!(made(), 64, "a request that states a rule is made");
        let retried = PlaceRequest {
            attempt: 1,
            tried: &tried,
            ..stated(&members, of_tokens(&long))
        };
        let placement = engine.place(&retried).expect("a placement");
        let placed = (placement.id(), placement.profile);
        assert_eq!(placed, (only, "long"), "the one worker not tried");
        assert_eq!(made(), 64, "a retry is made");
    }
}

/// A short prompt misses the only binding for this model in one spec. In the other,
/// neither binding names the model. Both refusals come from binding lookup.
#[test]
fn a_request_no_binding_takes_is_declined_as_under_any_document() {
    let mut untaken = by_size();
    "other-*".clone_into(&mut untaken.bindings[1].matcher.model);
    let mut unnamed = untaken.clone();
    "other-*".clone_into(&mut unnamed.bindings[0].matcher.model);
    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    for (document, tokens) in [(&untaken, &short[..]), (&unnamed, &long[..])] {
        let engine = hosted(engine_with(document).0);
        assert_eq!(asked_first(engine), (SingleFirst::Drawn, true));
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
    let engine = hosted(engine_with(&untaken).0);
    let members = PublishedList::new(pool(8));
    let placed = engine.place(&stated(&members, of_tokens(&long)));
    assert_eq!(placed.expect("a placement").profile, "long");
}

/// The list saves single-request bindings only for its first model and only with a request
/// field. Other models use engine lookup even when both bindings match every model.
#[test]
fn a_list_keeps_the_bindings_its_models_requests_can_take() {
    let engine = hosted(engine_with(&by_size()).0);
    let members = PublishedList::new(pool(8));
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let spec = &loaded.document.spec;
    let places = |model: &str| {
        let (word, kept) = own.alone_and_kept(spec, model);
        assert!(word.is_none(), "no profile by the word");
        let takers = kept.and_then(|kept| kept.4.as_ref());
        takers.map(|takers| takers.places())
    };
    assert_eq!(places(MODEL), Some(vec![0, 1]), "both bindings");
    assert_eq!(places("another-model"), None, "another model's");

    let (long, short) = ([7_u32; 8], [7_u32; 7]);
    for (tokens, profile) in [(&long[..], "long"), (&short[..], "power_of_two")] {
        for model in [MODEL, "another-model"] {
            let request = PlaceRequest {
                prompt: of_tokens(tokens),
                ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
            };
            let mut placement = engine.place(&request).expect("a placement");
            assert_eq!(placement.profile, profile, "{model}");
            placement.sent(Side::Single);
            placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        }
    }
    assert_eq!(places(MODEL), Some(vec![0, 1]), "kept for the list's model");

    let engine = hosted(engine_with(&stock()).0);
    let members = PublishedList::new(pool(8));
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let (word, kept) = own.alone_and_kept(&loaded.document.spec, MODEL);
    assert!(word.is_some(), "the list's bare word");
    let takers = kept.and_then(|kept| kept.4.as_ref());
    assert!(takers.is_none(), "no request field");
}
