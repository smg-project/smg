//! The cases of a single request that names its profile
//! ([`InProcess::place_overriding`]).

use super::*;
use crate::{
    document::spec::{Override, ProfileNames, SpecError},
    engine::{
        decision::PROFILE_OVERRIDE,
        in_process::{document::SingleFirst, single::ID_RUN},
    },
    policies::consistent_hashing,
    tracking::lease::LeaseId,
};

mod matched;

/// The decline of a request that names a profile its binding cannot take.
pub(super) const DECLINED: Unplaced = Unplaced::Shed {
    reason: ShedReason::PolicyDeclined,
    emptied_by: PROFILE_OVERRIDE,
    retry_after_secs: 1,
    side: None,
};

/// A spec of three profiles and one binding, written as `binding` says.
/// `first` takes the first worker of the list, `turns` the next worker in
/// rotation, and `shade` is `first` under another name.
pub(super) fn spec(binding: &str) -> PolicySpec {
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {{
                "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "shade": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
            }},
            "bindings": [{binding}]
        }}"#
    );
    serde_json::from_str(&text).expect("the spec parses")
}

/// `document` in the engine of a host that hands the engine the profile a
/// request names, as its catalog says. Over the stock catalog the
/// validator refuses a binding that says `override: allowed`.
pub(super) fn naming(document: &PolicySpec) -> InProcess {
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]);
    InProcess::new(spec.expect("the document validates"))
}

/// [`spec`] in an engine such a host holds.
fn engine(binding: &str) -> &'static InProcess {
    hosted(naming(&spec(binding)))
}

/// The place in `list` of the worker a call placed its request on, with
/// the label of the profile that decided.
pub(super) fn went(
    list: &[Arc<dyn Worker>],
    placed: Result<Placement<'_>, Unplaced>,
) -> (usize, &'static str) {
    let placement = placed.expect("a placement");
    let at = list
        .iter()
        .position(|worker| Arc::ptr_eq(worker, &placement.worker));
    (at.expect("a worker of the list"), placement.profile)
}

/// The built-in `manual` preset with the rotation's profile beside its own,
/// under a binding that says `override: allowed`. A keyed request takes a
/// lease under either profile, for the session table's word.
fn manual_allowed() -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let turns = spec(r#"{ "profile": "turns" }"#).profiles.remove("turns");
    let turns = turns.expect("the rotation's profile");
    document.profiles.insert("turns".to_owned(), turns);
    document.bindings[0].profile_override = Override::Allowed;
    document
}

/// Whether `places` are the turns of one rotation over four workers: each
/// the worker behind the one before it.
pub(super) fn rotates(places: &[usize]) -> bool {
    places.windows(2).all(|turn| turn[1] == (turn[0] + 1) % 4)
}

/// Under a binding that says `override: allowed`, a request that names a
/// profile is decided by it, and one that names none by the binding's own.
/// The named profile decides as the same spec decides with the binding's
/// `profile` written as that name. Here that is a rotation's turns, a
/// worker each, where the binding's own profile takes the first worker
/// each time. The plain requests between them take no turn of that
/// rotation.
#[test]
fn a_request_that_names_a_profile_is_decided_by_that_profile() {
    let allowed = engine(r#"{ "profile": "first", "override": "allowed" }"#);
    let written = engine(r#"{ "profile": "turns" }"#);
    let list = pool(4);
    let (members, again) = (
        PublishedList::new(Arc::clone(&list)),
        PublishedList::new(Arc::clone(&list)),
    );
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let other = PlaceRequest::of(MODEL, WorkerLists::Single(again.lent()));
    let (mut named, mut as_written) = (Vec::new(), Vec::new());
    for turn in 0..8 {
        let own = went(&list, allowed.place(&request));
        assert_eq!(own, (0, "first"), "turn {turn}: the binding's own profile");
        let (at, label) = went(&list, allowed.place_overriding(&request, b"turns"));
        assert_eq!(label, "turns", "turn {turn}: the named profile's label");
        named.push(at);
        let (at, label) = went(&list, written.place(&other));
        assert_eq!(label, "turns", "turn {turn}");
        as_written.push(at);
    }
    assert!(rotates(&named), "{named:?}: the named profile takes turns");
    assert!(
        rotates(&as_written),
        "{as_written:?}: as the spec that writes it"
    );
}

/// A name the binding cannot take declines the request under the engine's
/// own name. Such a name is one no profile of the spec bears, or the name
/// of a profile the binding could not name. Here that is the binding's
/// shadow: the validator refuses a spec whose live decisions use a shadow
/// profile. The same request with no name is placed.
#[test]
fn a_name_the_binding_cannot_take_declines_the_request() {
    let allowed = engine(r#"{ "profile": "first", "shadow": "shade", "override": "allowed" }"#);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    for name in ["nobody", "shade", "Turns", "turns "] {
        let declined = allowed.place_overriding(&request, name.as_bytes());
        assert_eq!(declined.err(), Some(DECLINED), "{name}");
    }
    let declined = allowed.place_overriding(&request, &[0xff, 0xfe]);
    assert_eq!(declined.err(), Some(DECLINED), "a name that is no text");
    assert_eq!(went(&list, allowed.place(&request)), (0, "first"));
    let (_, label) = went(&list, allowed.place_overriding(&request, b"turns"));
    assert_eq!(label, "turns", "a profile the binding could name");
}

/// A host's judge is asked of each document a named profile is validated
/// as ([`StageRegistry::judged_by`]): the spec with the binding's profile
/// written as the named one. A judge that refuses by a binding's profile
/// takes the spec as it is written, and a request that names the profile
/// it refuses is declined, as one that names a profile the validator
/// refuses is. A profile the judge takes is named as before, and the spec
/// that writes the refused profile is refused in the judge's words.
#[test]
fn a_profile_the_hosts_judge_refuses_is_one_no_request_names() {
    fn refusal() -> SpecError {
        SpecError::BadField {
            path: "bindings[0].profile".to_owned(),
            value: "turns".to_owned(),
            reason: "a profile this host binds",
        }
    }
    // A host that binds no rotation.
    let judge = |document: &PolicySpec| {
        let mut bound = document.bindings.iter().map(|binding| &binding.profile);
        if bound.any(|profile| profile.as_ref().and_then(ProfileNames::one) == Some("turns")) {
            return Err(refusal());
        }
        Ok(())
    };
    let catalog = StageRegistry::builtin().naming_profiles().judged_by(judge);
    let document = spec(r#"{ "profile": "first", "override": "allowed" }"#);
    let taken = AppliedSpec::validate_in(&document, &catalog, &[]);
    let allowed = hosted(InProcess::new(taken.expect("the spec as it is written")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let declined = allowed.place_overriding(&request, b"turns");
    assert_eq!(declined.err(), Some(DECLINED), "the refused profile");
    let (_, label) = went(&list, allowed.place_overriding(&request, b"shade"));
    assert_eq!(label, "shade", "a profile the judge takes");
    assert_eq!(went(&list, allowed.place(&request)), (0, "first"));
    let written = spec(r#"{ "profile": "turns" }"#);
    let refused = AppliedSpec::validate_in(&written, &catalog, &[]);
    assert_eq!(refused.err(), Some(refusal()));
}

/// A request that names no profile its binding takes another for is placed
/// as `place` places it. That is one with an empty name, one that names
/// the binding's own profile, and any name under a binding that does not
/// say `override: allowed`. Each takes the next turn of the one rotation
/// its binding's profile turns, between two plain calls.
#[test]
fn a_request_that_names_no_other_profile_is_placed_as_place_places_it() {
    let bindings = [
        r#"{ "profile": "turns", "override": "allowed" }"#,
        r#"{ "profile": "turns", "override": "locked" }"#,
        r#"{ "profile": "turns" }"#,
    ];
    for (binding, locked) in bindings.into_iter().zip([false, true, true]) {
        let engine = engine(binding);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        let turns = [
            went(&list, engine.place(&request)),
            went(&list, engine.place_overriding(&request, b"")),
            went(&list, engine.place_overriding(&request, b"turns")),
            went(&list, engine.place(&request)),
        ];
        assert_eq!(turns.map(|(_, label)| label), ["turns"; 4], "{binding}");
        let places = turns.map(|(at, _)| at);
        assert!(rotates(&places), "{binding}: {places:?} are one rotation's");
        // A single request keeps no name of its binding's own profile: no
        // later decision of it reads one.
        let own = engine.place_overriding(&request, b"turns");
        assert!(own.is_ok_and(|own| own.named.is_none()), "{binding}");
        // A locked binding ignores a name: another profile's, and no
        // profile's. Its own profile decides.
        let other = engine.place_overriding(&request, b"first");
        let label = if locked { "turns" } else { "first" };
        assert_eq!(went(&list, other).1, label, "{binding}");
        let nobody = engine.place_overriding(&request, b"nobody");
        match nobody {
            Ok(placement) => assert!(locked && placement.profile == "turns", "{binding}"),
            Err(refused) => assert!(!locked && refused == DECLINED, "{binding}: {refused:?}"),
        }
    }
}

/// A request is asked first what the spec that decides it has a single
/// request asked first: the named profile's spec for a request that names
/// a profile, the spec in force for one that names its binding's own.
/// `turns`, the rotation's preset profile, has the place asked, ahead of
/// the request's maker. `whole` is that profile with the `not-overloaded`
/// filter left out. One pick always holds that test, so its place asks a
/// whole decision. Under a binding that writes either, the requests that
/// name `turns` take that rotation's turns, a worker each, and the
/// requests that name `whole` between them take none.
#[test]
fn a_named_request_is_asked_first_what_its_profiles_spec_asks() {
    for own in ["whole", "turns"] {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        document.generation = 1;
        let turns = document.profiles.remove("round_robin");
        let turns = turns.expect("the preset's profile");
        let mut whole = turns.clone();
        whole.filter = vec!["healthy".into()];
        document.profiles.insert("turns".to_owned(), turns);
        document.profiles.insert("whole".to_owned(), whole);
        let binding = &mut document.bindings[0];
        binding.profile = Some(own.into());
        binding.profile_override = Override::Allowed;
        let engine = hosted(naming(&document));
        let first = |name: &[u8]| {
            let in_force = engine.in_force();
            let named = in_force.named(0, name);
            let named = named.expect("a profile the binding can name");
            let named = named.and_then(|(named, _)| named);
            named.map_or(in_force.single_first, |named| named.single_first)
        };
        assert_eq!(first(b"turns"), SingleFirst::Place, "{own}");
        assert_eq!(first(b"whole"), SingleFirst::Decision, "{own}");
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        let mut turns = Vec::new();
        for turn in 0..8 {
            let (at, label) = went(&list, engine.place_overriding(&request, b"turns"));
            assert_eq!(label, "turns", "{own}, turn {turn}");
            turns.push(at);
            let other = went(&list, engine.place_overriding(&request, b"whole"));
            assert_eq!(other.1, "whole", "{own}, turn {turn}");
        }
        assert!(rotates(&turns), "{own}: {turns:?} are one rotation's");
    }
}

/// A request over a pair's two lists under a spec that binds no pair is
/// declined under `binding`, as `place` declines it, where it names a
/// profile its model's binding could take: the spec with that binding
/// written so binds no pair either. A name that binding cannot take
/// declines it under the engine's own name, as it declines any request.
/// The cases of a pair's own binding stand in `pair/overriding.rs`.
#[test]
fn a_pair_under_a_spec_that_binds_no_pair_is_declined_whatever_it_names() {
    let engine = engine(r#"{ "profile": "first", "override": "allowed" }"#);
    let members = PublishedList::new(pool(4));
    let classes = PartnerClasses::default();
    let pair = WorkerLists::Pair(pair_of(&members, &classes));
    let request = PlaceRequest::of(MODEL, pair);
    let plain = engine.place(&request).err();
    assert!(plain.is_some(), "the spec binds no pair");
    for name in ["", "first", "turns"] {
        let named = engine.place_overriding(&request, name.as_bytes()).err();
        assert_eq!(named, plain, "{name}");
    }
    let nobody = engine.place_overriding(&request, b"nobody").err();
    assert_eq!(nobody, Some(DECLINED), "a name no profile bears");
}

/// A single request needs no number of the profile it names: no later
/// decision of it reads the name. A profile whose name the process has no
/// number left for decides it all the same.
#[test]
fn a_single_request_names_a_profile_whose_name_has_no_number() {
    let allowed = spec(r#"{ "profile": "first", "override": "allowed" }"#);
    let engine = hosted(naming(&allowed).with_no_number());
    let members = PublishedList::new(pool(4));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let placed = engine.place_overriding(&request, b"turns");
    assert_eq!(placed.map(|placed| placed.profile).ok(), Some("turns"));
}

/// A named profile decides with the stage objects of the spec in force,
/// and under the binding's sessions rule over the one session table. A key
/// that a plain request pinned is followed by a request that names another
/// profile, and a key such a request pinned by a plain one.
#[test]
fn a_named_profile_keeps_the_specs_stages_and_its_session_pins() {
    let engine = hosted(naming(&manual_allowed()));

    let in_force = engine.in_force();
    let binding = in_force
        .spec
        .engine()
        .binding_position(MODEL, Phase::Single);
    let named = in_force.named(binding.expect("the binding"), b"turns");
    let named = named.ok().flatten().and_then(|(named, _)| named);
    let named = named.expect("the named profile's spec");
    let (own, kept) = (in_force.spec.engine(), named.spec.engine());
    assert_eq!(own.profiles().len(), kept.profiles().len());
    for (own, kept) in own.profiles().iter().zip(kept.profiles()) {
        assert!(Arc::ptr_eq(own, kept), "{}: one set of stages", own.name);
    }
    assert!(
        ptr::eq(own.sessions(), kept.sessions()),
        "one session table"
    );

    let members = PublishedList::new(pool(16));
    let went = |key: &str, name: &[u8]| {
        let headers = [(MANUAL_SESSION_HEADER, key)];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let mut placement = engine
            .place_overriding(&request, name)
            .expect("a placement");
        placement.sent(Side::Single);
        (placement.id(), placement.profile)
    };
    let keys = ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"];
    for (at, key) in keys.into_iter().enumerate() {
        // A key's first request by turns: a plain one, then a named one.
        let (first, then): (&[u8], &[u8]) = if at % 2 == 0 {
            (b"", b"turns")
        } else {
            (b"turns", b"")
        };
        let (home, _) = went(key, first);
        for name in [then, first, then] {
            assert_eq!(went(key, name).0, home, "{key} follows its pin");
        }
    }
    assert_eq!(
        own.sessions().len(),
        keys.len(),
        "a pin a key, in one table"
    );
    assert_eq!(went("talk-1", b"turns").1, "turns");
    assert_eq!(went("talk-1", b"").1, "manual");
}

/// A decision the engine kept of a request that named its profile is found
/// by the request's id, and names the profile that decided.
#[test]
fn a_kept_decision_names_the_profile_the_request_named() {
    let mut document = spec(r#"{ "profile": "first", "override": "allowed" }"#);
    document.explain.sample = 1;
    let engine = hosted(naming(&document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asked = |id: &'static str, name: &[u8]| {
        let request = PlaceRequest {
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        went(&list, engine.place_overriding(&request, name));
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        let names = record.names(engine.standing_spec().engine());
        names.expect("the record's names").profile
    };
    assert_eq!(asked("plain", b""), "first");
    assert_eq!(asked("named", b"turns"), "turns");
    // The newest record of an id, whichever spec kept it.
    assert_eq!(asked("both", b"turns"), "turns");
    assert_eq!(asked("both", b""), "first");
    assert_eq!(asked("both", b"turns"), "turns");
}

/// A shadow asked beside a request that named its profile is counted for
/// the request's binding, with the shadows of its plain requests.
#[test]
fn a_shadow_beside_a_named_profile_counts_for_the_binding() {
    let binding = r#"{ "profile": "first", "shadow": "shade", "override": "allowed" }"#;
    let engine = engine(binding);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let counted = || {
        let mut all = 0;
        engine.shadow_counts(|count| all += count.count);
        all
    };
    assert_eq!(counted(), 0);
    for _ in 0..3 {
        went(&list, engine.place(&request));
    }
    assert_eq!(counted(), 3, "a shadow a plain request");
    for _ in 0..5 {
        went(&list, engine.place_overriding(&request, b"turns"));
    }
    assert_eq!(counted(), 8, "and one a request that named its profile");
}

/// The profile that decides the request says whether its number holds it.
/// The named ring takes the worker at that number. The named rotation
/// takes a turn, and the binding's own profile takes the first worker.
#[test]
fn the_profile_a_request_names_decides_whether_its_number_holds_it() {
    let mut document = spec(r#"{ "profile": "first", "override": "allowed" }"#);
    let ring = consistent_hashing::profile();
    document.profiles.insert("ring".to_owned(), ring);
    target::names_target(&mut document);
    let engine = hosted(naming(&document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let mut turns = Vec::new();
    for at in [2, 0, 3, 2] {
        let number = at.to_string();
        let headers = [(target::TARGET, number.as_str())];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let named = went(&list, engine.place_overriding(&request, b"ring"));
        assert_eq!(named, (at, "ring"));
        let (turn, profile) = went(&list, engine.place_overriding(&request, b"turns"));
        assert_eq!(profile, "turns");
        turns.push(turn);
        assert_eq!(went(&list, engine.place(&request)), (0, "first"));
    }
    assert!(rotates(&turns), "{turns:?}");
}

/// A request that names a profile is decided by it under the one spec its
/// call read, whichever spec is put in force meanwhile. Two specs take
/// turns in force here, one that binds `first` and one that binds `turns`,
/// and each says `override: allowed`. A request that names `first` is
/// decided by `first` under either: it is the binding's own profile under
/// one and a named profile under the other.
#[test]
fn a_spec_put_in_force_mid_call_leaves_the_profile_a_request_named() {
    let catalog = StageRegistry::builtin().naming_profiles();
    let stated = |generation: u64| {
        let profile = if generation % 2 == 1 {
            "first"
        } else {
            "turns"
        };
        let binding = format!(r#"{{ "profile": "{profile}", "override": "allowed" }}"#);
        let mut document = spec(&binding);
        document.generation = generation;
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        spec.expect("the document validates")
    };
    let engine = hosted(InProcess::new(stated(1)));
    let next: Vec<_> = (2..=512).map(stated).collect();
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    thread::scope(|scope| {
        let applier = scope.spawn(|| {
            for spec in next {
                let applied = engine.apply(spec);
                applied.expect("a number above the standing one");
            }
        });
        while !applier.is_finished() {
            let placed = engine.place_overriding(&request, b"first");
            assert_eq!(went(&list, placed).1, "first");
        }
    });
}

/// One count toward a sample runs across a thread's requests under a spec,
/// whichever profile each names. Under `explain.sample: 3` every third
/// decision is kept, where the requests name a profile and none in turn.
#[test]
fn one_sample_count_runs_across_the_profiles_a_threads_requests_name() {
    let mut document = spec(r#"{ "profile": "first", "override": "allowed" }"#);
    document.explain.sample = 3;
    let engine = hosted(naming(&document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"];
    for (turn, id) in ids.into_iter().enumerate() {
        let request = PlaceRequest {
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let name: &[u8] = if turn % 2 == 1 { b"turns" } else { b"" };
        went(&list, engine.place_overriding(&request, name));
    }
    let kept = ids.map(|id| {
        let record = engine.explained(id.as_bytes())?;
        let names = record.names(engine.standing_spec().engine());
        Some(names.expect("the record's names").profile)
    });
    let kept = kept.each_ref().map(|profile| profile.as_deref());
    let (first, turns) = (Some("first"), Some("turns"));
    let every_third = [None, None, first, None, None, turns, None, None, first];
    assert_eq!(kept, every_third);
}

/// One run of lease ids serves a thread's requests under a spec, whichever
/// profile each names. Eight keyed requests name a profile and none in
/// turn, and each takes a lease. Their ids come of one run: the word every
/// deciding thread shares is written once.
#[test]
fn one_run_of_lease_ids_serves_the_profiles_a_threads_requests_name() {
    let engine = hosted(naming(&manual_allowed()));
    let members = PublishedList::new(pool(16));
    for turn in 0..8 {
        let key = format!("talk-{turn}");
        let headers = [(MANUAL_SESSION_HEADER, key.as_str())];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let name: &[u8] = if turn % 2 == 1 { b"turns" } else { b"" };
        let placed = engine.place_overriding(&request, name);
        placed.expect("a placement");
    }
    let taken = engine.leases.0.load(atomic::Ordering::Relaxed);
    assert_eq!(taken, LeaseId::OWN + ID_RUN, "eight ids of one run");
}

/// The spec in force says what a named request reads. A binding that says
/// `override: allowed` lets a request name any profile of the spec, so the
/// engine answers for the binding with every profile's needs: for a model
/// and a phase, for a phase, and in the binding's rows. Here the binding's
/// own profile reads nothing of a prompt, and the `cache_aware` preset's
/// profile beside it reads who holds one. The same spec with the binding
/// locked says its own profile's needs alone.
#[test]
fn the_spec_in_force_says_what_a_named_request_reads() {
    let document = |word: Override| {
        let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.generation = 1;
        let first = spec(r#"{ "profile": "first" }"#).profiles.remove("first");
        let first = first.expect("the profile that takes the first worker");
        document.profiles.insert("first".to_owned(), first);
        document.bindings[0].profile = Some("first".into());
        document.bindings[0].profile_override = word;
        naming(&document)
    };
    // What the spec in force answers for the binding, and its profiles'
    // needs: the binding's own, and every profile's.
    let said = |host: &InProcess| {
        let in_force = host.in_force();
        let engine = in_force.spec.engine();
        let rows = engine.needs_rows();
        let row = rows.iter().find(|row| row.1 == Phase::Single);
        let answers = [
            engine.needs_for(MODEL, Phase::Single),
            engine.needs_for_phase(Phase::Single),
            row.map(|row| row.2).unwrap_or_default(),
        ];
        let own = engine.binding(MODEL, Phase::Single).expect("the binding");
        let own = engine.profiles()[usize::from(own.profile)].needs();
        let profiles = engine.profiles().iter();
        let every = profiles.fold(Needs::default(), |all, profile| all.or(profile.needs()));
        (answers, own, every)
    };

    let (answers, own, every) = said(&document(Override::Allowed));
    assert!(every.affinity && !own.affinity, "{every:?} beside {own:?}");
    assert_eq!(answers, [every; 3], "every profile the request could name");

    let (answers, own, _) = said(&document(Override::Locked));
    assert_eq!(answers, [own; 3], "the binding's own profile alone");
}

/// A request that names another profile is not the canary's to draw. Here
/// the binding's canary takes every request its own profile would decide:
/// a plain one, and one that names the binding's own profile, which names
/// none. A request that names `turns` takes a turn of its rotation each
/// time, as under a binding that writes no canary.
#[test]
fn a_named_request_is_not_drawn_by_its_bindings_canary() {
    let canary = r#""canary": { "profile": "shade", "percent": 100 }"#;
    let allowed = engine(&format!(
        r#"{{ "profile": "first", "override": "allowed", {canary} }}"#
    ));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let mut named = Vec::new();
    for turn in 0..8 {
        let (_, plain) = went(&list, allowed.place(&request));
        assert_eq!(plain, "shade", "turn {turn}: the canary takes a plain one");
        let (_, own) = went(&list, allowed.place_overriding(&request, b"first"));
        assert_eq!(own, "shade", "turn {turn}: and one that names no other");
        let (at, label) = went(&list, allowed.place_overriding(&request, b"turns"));
        assert_eq!(label, "turns", "turn {turn}: the named profile decides");
        named.push(at);
    }
    assert!(rotates(&named), "{named:?}: the named profile takes turns");
}

/// Under a binding that names a canary and a shadow, the shadow is asked
/// beside every request the canary does not decide. A plain request the
/// draw leaves is shadowed, and one the canary decides is not. A request
/// that names a profile is decided under the spec held for that name,
/// which keeps the shadow and leaves the canary out: it is shadowed each
/// time, here under the name of the canary's own profile.
#[test]
fn a_shadow_beside_a_canary_counts_every_request_the_canary_left() {
    let canary = r#""canary": { "profile": "turns", "percent": 50 }"#;
    let engine = engine(&format!(
        r#"{{ "profile": "first", "shadow": "shade", "override": "allowed", {canary} }}"#
    ));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let counted = || {
        let mut all = 0;
        engine.shadow_counts(|count| all += count.count);
        all
    };
    let mut left = 0;
    for _ in 0..64 {
        let (_, label) = went(&list, engine.place(&request));
        left += u64::from(label == "first");
    }
    assert!(
        (1..64).contains(&left),
        "{left} of 64: the draw takes a share"
    );
    assert_eq!(counted(), left, "a shadow a request the canary left");
    for turn in 0..5 {
        let (_, label) = went(&list, engine.place_overriding(&request, b"turns"));
        assert_eq!(label, "turns", "turn {turn}: the named profile decides");
    }
    assert_eq!(
        counted(),
        left + 5,
        "and one a request that named its profile"
    );
}
