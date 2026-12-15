//! The cases of a single request's place drawn under the binding the
//! request's own facts find ([`drawn_ahead`]), in a document a binding
//! of which matches by a fact of the request: which documents ask that
//! draw, that a plain request is drawn under the binding it finds with no
//! request made, that the place is the one its decision names first at one
//! seed, over every kind of list, and which requests are asked their
//! decision as under any document.

use super::{super::bare::of_tokens, *};
use crate::engine::{framework::InTheWay, in_process::hold::NoAsker};

/// A scorer that says it reads of a request its seed and the decision's
/// instant alone, and scores a row by its place in its list, a later place
/// the better: of the two rows a draw names, its profile takes the later
/// at every seed. It notes the most output tokens a request it scored for
/// stated. A request made states them, and facts stated with no request
/// made leave them at zero.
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

/// The preset with a second profile, `long`, under a binding ahead of the
/// preset's own that asks a prompt of eight tokens or more. `long` is the
/// preset's profile with [`Later`] for its scorer: every single place is
/// drawn but for that match, and of two rows drawn the two profiles do not
/// name the same one at every seed.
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

/// [`by_size`] where a list wholly over its thresholds is shed under the
/// preset's own binding, and placed under the first as before: what a
/// request is answered there says which binding took it.
fn shedding_short() -> PolicySpec {
    let mut document = by_size();
    document.bindings[1].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    document
}

/// The crate's own stages and two of these cases, [`Later`] and [`Beside`]
/// as it reads the request, with what [`Later`] notes.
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

/// The engine of `document` over [`catalog`], with what [`Later`] notes.
fn engine_with(document: &PolicySpec) -> (InProcess, Arc<AtomicU32>) {
    let (stages, noted) = catalog();
    let spec = AppliedSpec::validate_in(document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the scorers"));
    (engine, noted)
}

/// What the document in force on `engine` has a single request over a list
/// asked first, and whether its draw is under the binding a request finds.
fn asked_first(engine: &InProcess) -> (SingleFirst, bool) {
    let in_force = engine.in_force();
    (in_force.single_first, in_force.first_ask.drawn_by_request)
}

/// [`asked_first`] of the engine of `document`.
fn asked_under(document: &PolicySpec) -> (SingleFirst, bool) {
    asked_first(&engine_with(document).0)
}

/// A document a binding of which matches by a fact of the request asks a
/// single request's draw first too, where every single place is drawn but
/// for its match: one bit beside the document's word says the draw is
/// under the binding a request's own facts find. A document that states no
/// request field leaves the bit unset. Each test of the bit has a document
/// it alone turns: a place that is not drawn, under either binding, a
/// header in the view, a sample kept and a source of a routing value. A
/// profile that reads holders has the case below. No answer a caller
/// reads of the place turns: it is named the match, as before.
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
    // A header the view shows: the facts that find a binding would take a
    // list of headers made.
    let mut shown = by_size();
    shown.view.headers = vec!["x-team".to_owned()];
    assert_eq!(asked_under(&shown), decided, "a header in the view");
    let mut sampled = by_size();
    sampled.explain.sample = 1;
    assert_eq!(asked_under(&sampled), decided, "a sample kept");
    // A source of a routing value, over a catalog that says its host keys
    // a request by the binding that takes it.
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

/// A binding that says `override: allowed` states every profile's needs
/// for a single request, a profile's that no single place names too
/// (`Engine::allow_override`). Here that is the `cache_aware` preset's
/// profile, which reads who holds a prompt. Every single place of the
/// document is still drawn but for its match and its sends are still
/// owed alone, and its single decisions are said to read holders: a
/// list's bare word is refused such a document, and so is the draw under
/// a request's binding. A request is asked its decision first there, as
/// before. The same document with its bindings locked keeps the draw.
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

/// Under such a document the call draws a plain request under the binding
/// its own facts find, with no request made: a prompt of eight tokens
/// under `long`, a shorter one and none under the preset's own profile.
/// What a placement shows parts the two bindings. Its profile's name is
/// one. A list's first worker is another: `long` takes the later of two
/// rows drawn and so never names it, and the preset's profile does. And
/// where every worker is over its threshold the first binding lifts the
/// veto and places, and the second sheds. So a request drawn under the
/// other binding fails here. The send is owed, and counted once by its
/// worker's rank, its size and its instant, where the draw names the place
/// and where the decision does, over a list of one worker. No lease takes
/// an id, and no request is made: the scorer of `long` is handed facts
/// that leave what a request made states at its default.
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
            // Of two rows drawn `long` takes the later: never the first
            // of its list. Two rows of a list of two or three that tie
            // are ordered by the seed: the first is named.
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

/// Holds the place drawn for a request of `prompt` over `list`, under the
/// binding its own facts find, to the first target of the decision the
/// request made is given at one seed and instant, at 64 seeds: a refusal
/// is compared whole. `label` is the profile that binding names. Answers
/// the workers placed, by their place in the list.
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
        let target = loaded.place_drawn(own, profile, &mut facts, now);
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

/// The place drawn under the binding a request finds is the first target
/// of the decision the request made is given, at every seed, for a prompt
/// either binding takes: over lists that stand, from one worker up, over
/// a list of which a worker is over its threshold and one whose every
/// worker is, and over a list that states ranks. Where the draw is not
/// asked of the list, or names no worker, the decision the same facts are
/// given names the place, under the same binding. Of two rows drawn `long`
/// takes the later, so it names no list's first worker, and the preset's
/// profile does. Where every worker is over its threshold the first
/// binding lifts the veto and the second sheds.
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
        // One worker over its threshold is placed under neither.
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
        // Two engines of four ranks each: a list that holds ranks.
        let (ranks, _) = engines(&[4, 4]);
        let placed = held_by_its_binding(engine, &ranks, prompt, label);
        assert!(!placed.is_empty(), "{placed:?} over ranks under {label}");
    }
}

/// A request that states a rule of its route, and one that is not plain,
/// are asked their decision under such a document as under any: each is
/// made, the rule is asked, and a retry leaves the workers it tried. The
/// binding its facts find decides it.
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
    // What the request made stated, read once.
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

/// A request no binding takes, and one of a model no binding names, are
/// asked their decision under such a document as under any: the call
/// declines each under the binding's name. A request the one binding that
/// names its model takes is drawn under it.
#[test]
fn a_request_no_binding_takes_is_declined_as_under_any_document() {
    // The preset's own binding names another model: a shorter prompt of
    // this one finds no binding.
    let mut untaken = by_size();
    "other-*".clone_into(&mut untaken.bindings[1].matcher.model);
    // Both bindings name another model: no request of this one finds one.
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

/// A list keeps the bindings that its first model's single requests can
/// take, beside its word of that model, under a document that states a
/// request field: each binding of this document takes every model. A
/// request of another model is handed none, and it is drawn under the
/// binding the engine's lookup finds, as before. Under a document that
/// states no request field a list keeps none.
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
