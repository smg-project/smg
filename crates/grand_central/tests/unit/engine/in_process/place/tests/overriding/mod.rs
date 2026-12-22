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

pub(super) const DECLINED: Unplaced = Unplaced::Shed {
    reason: ShedReason::PolicyDeclined,
    emptied_by: PROFILE_OVERRIDE,
    retry_after_secs: 1,
    side: None,
};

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

pub(super) fn naming(document: &PolicySpec) -> InProcess {
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]);
    InProcess::new(spec.expect("the document validates"))
}

fn engine(binding: &str) -> &'static InProcess {
    hosted(naming(&spec(binding)))
}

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

/// A keyed request takes a lease under either profile for the shared session table.
fn manual_allowed() -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let turns = spec(r#"{ "profile": "turns" }"#).profiles.remove("turns");
    let turns = turns.expect("the rotation's profile");
    document.profiles.insert("turns".to_owned(), turns);
    document.bindings[0].profile_override = Override::Allowed;
    document
}

pub(super) fn rotates(places: &[usize]) -> bool {
    places.windows(2).all(|turn| turn[1] == (turn[0] + 1) % 4)
}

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

#[test]
fn a_profile_the_hosts_judge_refuses_is_one_no_request_names() {
    fn refusal() -> SpecError {
        SpecError::BadField {
            path: "bindings[0].profile".to_owned(),
            value: "turns".to_owned(),
            reason: "a profile this host binds",
        }
    }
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
        let own = engine.place_overriding(&request, b"turns");
        assert!(own.is_ok_and(|own| own.named.is_none()), "{binding}");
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

#[test]
fn a_single_request_names_a_profile_whose_name_has_no_number() {
    let allowed = spec(r#"{ "profile": "first", "override": "allowed" }"#);
    let engine = hosted(naming(&allowed).with_no_number());
    let members = PublishedList::new(pool(4));
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let placed = engine.place_overriding(&request, b"turns");
    assert_eq!(placed.map(|placed| placed.profile).ok(), Some("turns"));
}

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

/// A call must resolve the name and place the request under the same spec.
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

fn delay_load_limit_spec(generation: u64, delay_ms: Option<u32>) -> PolicySpec {
    let delay = delay_ms
        .map(|ms| format!(r#", "sent_report_delay_ms": {ms}"#))
        .unwrap_or_default();
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": {generation},
            "profiles": {{
                "p1": {{ "filter": ["healthy"], "score": ["least-load"], "pick": "best"{delay} }},
                "p2": {{ "filter": ["healthy"], "pick": "random" }}
            }},
            "admissions": {{
                "adm": {{
                    "share": 1.0,
                    "load_limits": {{
                        "single": [{{
                            "metrics": [{{ "name": "sent.requests", "multiplier": 1.0 }}],
                            "limit": 2.0
                        }}]
                    }},
                    "scheduler": {{
                        "mode": "enforce",
                        "retry_after_s": {{ "min": 1, "max": 5 }},
                        "queues": [{{ "size": 4, "timeout_ms": 100 }}]
                    }}
                }}
            }},
            "bindings": [{{
                "match": {{ "model": "*" }},
                "plan": "single",
                "profile": "p1",
                "admission": "adm",
                "override": "allowed"
            }}]
        }}"#
    );
    serde_json::from_str(&text).expect("the spec parses")
}

fn delay_load_limit_catalog() -> StageRegistry {
    StageRegistry::builtin()
        .naming_profiles()
        .holding_requests()
        .counting_worker_load()
        .stating_hosts()
}

fn admission_used(engine: &InProcess) -> Vec<f64> {
    let mut used = Vec::new();
    engine.admission_load_limits(|row| used.push(row.used));
    used
}

#[test]
fn a_named_profile_is_kept_when_the_binding_profile_sets_sent_report_delay_ms_under_a_load_limit() {
    use crate::tracking::lease::TransportClass;

    let catalog = delay_load_limit_catalog();
    let document = delay_load_limit_spec(1, Some(100));

    let mut inspected =
        AppliedSpec::validate_in(&document, &catalog, &[]).expect("the spec validates");
    let named = inspected.take_named();
    let names: Vec<&str> = named.iter().map(|entry| entry.name.as_ref()).collect();
    assert_eq!(names, ["p1", "p2"]);
    let p2_spec = named
        .iter()
        .find(|entry| entry.name.as_ref() == "p2")
        .and_then(|entry| entry.spec.as_ref())
        .expect("override p2 has its own variant spec");
    assert!(
        Arc::ptr_eq(
            p2_spec.engine().admitted().expect("variant admission"),
            inspected.engine().admitted().expect("base admission"),
        ),
        "override shares the base generation's admission"
    );
    let base_credits = &inspected.engine().sent_credits;
    let variant_credits = &p2_spec.engine().sent_credits;
    assert_eq!(variant_credits.len(), base_credits.len());
    assert!(
        variant_credits
            .iter()
            .zip(base_credits)
            .all(|(variant, base)| Arc::ptr_eq(variant, base)),
        "override shares the base generation's dispatch counters"
    );

    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("the spec validates");
    let engine = hosted(InProcess::new(applied));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));

    let mut p1 = engine
        .place_overriding(&req, b"p1")
        .expect("base profile p1 places");
    assert_eq!(p1.profile, "p1");
    p1.sent(Side::Single);
    assert_eq!(admission_used(engine), [1.0]);

    let mut p2 = engine
        .place_overriding(&req, b"p2")
        .expect("valid override p2 places");
    assert_eq!(p2.profile, "p2");
    p2.sent(Side::Single);
    assert_eq!(admission_used(engine), [2.0]);

    assert_eq!(
        engine.place_overriding(&req, b"nobody").err(),
        Some(DECLINED)
    );

    p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p1);
    p2.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(p2);
    engine.admitted_swept(Instant::now());
    assert_eq!(admission_used(engine), [0.0]);
}

#[test]
fn a_named_profile_survives_hot_reload_raising_sent_report_delay_ms_under_a_load_limit() {
    use crate::tracking::lease::TransportClass;

    let catalog = delay_load_limit_catalog();
    let gen1 = AppliedSpec::validate_in(&delay_load_limit_spec(1, None), &catalog, &[])
        .expect("gen 1 validates");
    let engine = hosted(InProcess::new(gen1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));

    let mut first = engine
        .place_overriding(&req, b"p2")
        .expect("gen 1 override p2 places");
    first.sent(Side::Single);
    assert_eq!(admission_used(engine), [1.0]);

    let gen2 = AppliedSpec::validate_in(&delay_load_limit_spec(2, Some(100)), &catalog, &[])
        .expect("gen 2 validates");
    engine.apply(gen2).expect("gen 2 applies");

    let mut second = engine
        .place_overriding(&req, b"p2")
        .expect("gen 2 override p2 places after raising sent_report_delay_ms");
    assert_eq!(second.profile, "p2");
    second.sent(Side::Single);
    engine.admitted_swept(Instant::now());
    assert_eq!(admission_used(engine), [2.0]);

    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(first);
    second.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(second);
    engine.admitted_swept(Instant::now());
    assert_eq!(admission_used(engine), [0.0]);
}

fn load_limit_only_sent_timing_spec(
    generation: u64,
    ttl_ms: Option<u32>,
    delay_ms: Option<u32>,
    scheduled: bool,
) -> PolicySpec {
    use std::fmt::Write as _;

    let mut extra = String::new();
    if let Some(ms) = ttl_ms {
        let _ = write!(extra, r#", "sent_ttl_ms": {ms}"#);
    }
    if let Some(ms) = delay_ms {
        let _ = write!(extra, r#", "sent_report_delay_ms": {ms}"#);
    }
    let scheduler = if scheduled {
        r#", "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 5 },
            "queues": [{ "size": 4, "timeout_ms": 100 }]
        }"#
    } else {
        ""
    };
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": {generation},
            "profiles": {{
                "p1": {{ "filter": ["healthy"], "pick": "random"{extra} }},
                "p2": {{ "filter": ["healthy"], "pick": "random" }}
            }},
            "admissions": {{
                "adm": {{
                    "share": 1.0,
                    "load_limits": {{
                        "single": [{{
                            "metrics": [{{ "name": "sent.requests", "multiplier": 1.0 }}],
                            "limit": 2.0
                        }}]
                    }}{scheduler}
                }}
            }},
            "bindings": [{{
                "match": {{ "model": "*" }},
                "plan": "single",
                "profile": "p1",
                "admission": "adm",
                "override": "allowed"
            }}]
        }}"#
    );
    serde_json::from_str(&text).expect("the spec parses")
}

#[test]
fn a_named_profile_is_kept_when_only_a_load_limit_justifies_sent_timing() {
    use crate::{
        document::spec::{ProfileSpec, SpecError},
        tracking::lease::TransportClass,
    };

    let catalog = delay_load_limit_catalog();
    for (ttl_ms, delay_ms, scheduled) in [
        (None, Some(100), true),
        (Some(5_000), None, true),
        (Some(5_000), Some(100), true),
        (None, Some(100), false),
        (Some(5_000), None, false),
    ] {
        let document = load_limit_only_sent_timing_spec(1, ttl_ms, delay_ms, scheduled);

        let mut inspected =
            AppliedSpec::validate_in(&document, &catalog, &[]).expect("the spec validates");
        let named = inspected.take_named();
        let names: Vec<&str> = named.iter().map(|entry| entry.name.as_ref()).collect();
        assert_eq!(names, ["p1", "p2"]);
        let p2_spec = named
            .iter()
            .find(|entry| entry.name.as_ref() == "p2")
            .and_then(|entry| entry.spec.as_ref())
            .expect("override p2 has its own variant spec");
        assert!(Arc::ptr_eq(
            p2_spec.engine().admitted().expect("variant admission"),
            inspected.engine().admitted().expect("base admission"),
        ));
        let base_credits = &inspected.engine().sent_credits;
        let variant_credits = &p2_spec.engine().sent_credits;
        assert_eq!(variant_credits.len(), base_credits.len());
        assert!(variant_credits
            .iter()
            .zip(base_credits)
            .all(|(variant, base)| Arc::ptr_eq(variant, base)));

        let applied =
            AppliedSpec::validate_in(&document, &catalog, &[]).expect("the spec validates");
        let engine = hosted(InProcess::new(applied));
        let list = pool(1);
        let members = PublishedList::new(Arc::clone(&list));
        let req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));

        let mut p1 = engine
            .place_overriding(&req, b"p1")
            .expect("base profile p1 places");
        assert_eq!(p1.profile, "p1");
        p1.sent(Side::Single);
        assert_eq!(admission_used(engine), [1.0]);

        let mut p2 = engine
            .place_overriding(&req, b"p2")
            .expect("valid override p2 places");
        assert_eq!(p2.profile, "p2");
        p2.sent(Side::Single);
        assert_eq!(admission_used(engine), [2.0]);

        assert_eq!(
            engine.place_overriding(&req, b"nobody").err(),
            Some(DECLINED)
        );

        p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        drop(p1);
        p2.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        drop(p2);
        engine.admitted_swept(Instant::now());
        let expected_used = if ttl_ms.is_some() { [2.0] } else { [0.0] };
        assert_eq!(admission_used(engine), expected_used);
    }

    for (field, set_timing) in [
        (
            "profiles.p2.sent_report_delay_ms",
            (|p: &mut ProfileSpec| p.sent_report_delay_ms = Some(100)) as fn(&mut ProfileSpec),
        ),
        (
            "profiles.p2.sent_ttl_ms",
            (|p: &mut ProfileSpec| p.sent_ttl_ms = Some(5_000)) as fn(&mut ProfileSpec),
        ),
    ] {
        let mut invalid = load_limit_only_sent_timing_spec(1, None, Some(100), true);
        set_timing(invalid.profiles.get_mut("p2").expect("p2 profile"));
        let err = AppliedSpec::validate_in(&invalid, &catalog, &[])
            .expect_err("unbound p2 sent timing must still be refused");
        assert!(
            matches!(err, SpecError::BadField { ref path, .. } if path == field),
            "expected BadField on {field}, got {err:?}"
        );
    }
}

#[test]
fn a_named_profile_survives_hot_reload_adding_sent_timing_for_a_load_limit_alone() {
    use crate::tracking::lease::TransportClass;

    let catalog = delay_load_limit_catalog();
    let gen1 = AppliedSpec::validate_in(
        &load_limit_only_sent_timing_spec(1, None, None, true),
        &catalog,
        &[],
    )
    .expect("gen 1 validates");
    let engine = hosted(InProcess::new(gen1));
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let req = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));

    let mut first = engine
        .place_overriding(&req, b"p2")
        .expect("gen 1 override p2 places");
    first.sent(Side::Single);
    assert_eq!(admission_used(engine), [1.0]);

    let gen2 = AppliedSpec::validate_in(
        &load_limit_only_sent_timing_spec(2, None, Some(100), true),
        &catalog,
        &[],
    )
    .expect("gen 2 validates");
    engine.apply(gen2).expect("gen 2 applies");

    let mut second = engine
        .place_overriding(&req, b"p2")
        .expect("gen 2 override p2 places after adding sent_report_delay_ms");
    assert_eq!(second.profile, "p2");
    second.sent(Side::Single);
    engine.admitted_swept(Instant::now());
    assert_eq!(admission_used(engine), [2.0]);

    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(first);
    second.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(second);
    engine.admitted_swept(Instant::now());
    assert_eq!(admission_used(engine), [0.0]);
}
