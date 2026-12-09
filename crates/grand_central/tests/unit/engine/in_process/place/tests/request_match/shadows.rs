//! The cases of a shadow in a document one of whose bindings matches by a
//! fact of the request: the call finds a request's binding once, where it
//! decides, and the shadow of that binding decides behind the binding's own
//! profile. The shadow's word is counted by the binding's position.

use super::{
    sessions::{keyed_by_binding, moved, Host},
    *,
};
use crate::engine::{framework::DecisionScope, view::PoolFacts};

/// A shadow is its binding's, and decides behind the requests the
/// binding's canary leaves. Here prompts of eight tokens or more are the
/// first binding's, whose canary takes half of them and whose shadow
/// decides behind the rest, and every other request is the second's, which
/// names neither. Each long prompt is placed by the binding's own profile
/// or by its canary's, its kept record names the first binding, and the
/// shadow is counted once for each request the canary left: under the
/// first binding's position, and never under the second's. A short prompt
/// counts none.
#[test]
fn a_shadow_beside_a_request_match_decides_behind_the_requests_its_canary_leaves() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "next":{"filter":["healthy","not-tried"],"pick":"random"},
          "other":{"filter":["healthy","not-tried"],"pick":"random"},
          "short":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long",
           "shadow":"other","canary":{"profile":"next","percent":50}},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = hosted(engine_of(&document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed_by = |tokens: &[u32], id: &str| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let profile = engine.place(&request).expect("a placement").profile;
        let record = engine
            .explained(id.as_bytes())
            .expect("the decision is kept");
        (profile, record.binding)
    };
    let shadowed = || engine.shadow_kinds(0).iter().sum::<u64>();
    let mut left = 0;
    for at in 0..200 {
        let (profile, binding) = placed_by(&[7; 8], &format!("long-{at}"));
        assert_eq!(binding, Some(0), "request {at}");
        assert!(
            ["long", "next"].contains(&profile),
            "request {at}: {profile}"
        );
        left += u64::from(profile == "long");
        assert_eq!(shadowed(), left, "request {at}: {profile}");
    }
    assert!((60..=140).contains(&left), "{left} of 200 at a share of 50");
    for at in 0..50 {
        let short = placed_by(&[7; 7], &format!("short-{at}"));
        assert_eq!(short, ("short", Some(1)), "request {at}");
    }
    assert_eq!(shadowed(), left);
    assert_eq!(engine.shadow_kinds(1), [0; 4]);
}

/// A canary by `percent` draws a keyed request by its key where another
/// binding of the model names a shadow. Here a long prompt's binding
/// states a sessions rule and a canary, and a short prompt's names a
/// shadow. A session stays on one side while the share stands: every
/// request of one key names one profile, and no key's rows answer ahead of
/// the canary. Over many keys both profiles decide. The shadow is counted
/// for the short prompts alone, under its own binding's position.
#[test]
fn a_canary_draws_a_session_by_its_key_where_another_binding_names_a_shadow() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{
          "next":{"filter":["healthy"],"pick":"random"},
          "turns":{"filter":["healthy"],"pick":"round-robin"},
          "twin":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"sticky_header":"x-talk"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"turns",
           "sessions":"sticky",
           "canary":{"profile":"next","percent":50}},
          {"match":{"model":"*"},"profile":"turns","shadow":"twin"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = keyed_by_binding(&document, StageRegistry::builtin());
    let members = PublishedList::new(pool(4));
    let decided_by = |key: &str, tokens: usize| {
        let (headers, ids) = ([("x-talk", key)], [7; 8]);
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").profile
    };
    let mut next = 0;
    for session in 0..64 {
        let key = format!("talk-{session}");
        let first = decided_by(&key, 8);
        for _ in 0..4 {
            assert_eq!(decided_by(&key, 8), first, "{key}");
        }
        next += u32::from(first == "next");
    }
    assert!(
        (12..=52).contains(&next),
        "{next} of 64 keys at a share of 50"
    );
    assert_eq!(engine.shadow_kinds(0), [0; 4]);
    assert_eq!(engine.shadow_kinds(1), [0; 4]);
    for _ in 0..8 {
        assert_eq!(decided_by("talk-0", 7), "turns");
    }
    assert_eq!(engine.shadow_kinds(1).iter().sum::<u64>(), 8);
    assert_eq!(engine.shadow_kinds(0), [0; 4]);
}

/// A request is named its holders by its own word where a binding of its
/// model names a shadow. Here the cache-aware policy takes prompts of 128
/// tokens or more, a profile that reads no holder takes the rest, and each
/// binding names a shadow that reads none. A long prompt is named its
/// holders: its placement states what the workers hold of it. Its shadow
/// is named no row, and is counted under its binding. A short prompt is
/// stated nothing, as with no shadow beside it, and its shadow is counted
/// under its own.
#[test]
fn a_request_beside_a_shadowed_binding_is_named_its_holders_by_its_own_word() {
    use crate::{
        document::spec::ShadowSpec,
        engine::{decision::Overlap, in_process::single::tests::keyed_by_block},
    };

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    for name in ["plain", "twin"] {
        let plain = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
        let plain = serde_json::from_str(plain).expect("a profile");
        document.profiles.insert(name.to_owned(), plain);
    }
    let aware = document.bindings[0].clone();
    let Some(ProfileNames::One(held)) = aware.profile.clone() else {
        panic!("expected one profile");
    };
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":128}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings.push(aware);
    document.bindings[1].profile = Some("plain".into());
    for binding in &mut document.bindings {
        binding.shadow = Some(ShadowSpec::Profile("twin".to_owned()));
    }
    let engine = hosted(engine_of(&document));
    let members = PublishedList::new(pool(4));
    let place = |tokens: &[u32]| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&request).expect("a placement");
        (placed.profile, placed.overlap)
    };
    let long: Vec<u32> = (0..256).collect();
    let (profile, overlap) = place(&long);
    assert_eq!(profile, held);
    assert_ne!(overlap.of, 0, "a miss is stated of the request's blocks");
    let shadowed = |at| engine.shadow_kinds(at).iter().sum::<u64>();
    assert_eq!((shadowed(0), shadowed(1)), (1, 0));
    let short: Vec<u32> = (1_000..1_064).collect();
    assert_eq!(place(&short), ("plain", Overlap::NONE));
    assert_eq!((shadowed(0), shadowed(1)), (1, 1));
}

/// A shadow stands beside a routing key and a sessions rule on a binding
/// that asks. Here a long prompt's binding keys its requests by `x-talk`,
/// pins the key and names a shadow, and a short prompt's names nothing. A
/// keyed session keeps its worker turn after turn, as it does with no
/// shadow, and the shadow is counted once for each of its requests, under
/// the binding's position. A short prompt carries no key, takes the list's
/// turns and counts none.
#[test]
fn a_shadow_beside_a_key_and_a_rule_is_counted_for_each_request_of_its_binding() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-talk"]},
        "profiles":{
          "turns":{"filter":["healthy"],"pick":"round-robin"},
          "twin":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"ttl_s":600}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"turns",
           "routing_key":{"sources":[{"header":"x-talk"}]},"sessions":"sticky",
           "shadow":"twin"},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = keyed_by_binding(&document, StageRegistry::builtin());
    let host = Host::of(engine);
    let shadowed = || engine.shadow_kinds(0).iter().sum::<u64>();
    let talk = [("x-talk", "t-1")];
    let pinned = host.sent(8, &talk);
    assert_eq!((pinned.1.as_deref(), pinned.2), (Some("t-1"), Some(0)));
    assert_eq!(shadowed(), 1);
    for again in host.four(8, &talk) {
        assert_eq!(again, pinned);
    }
    assert_eq!(shadowed(), 5);
    let short = host.four(7, &talk);
    assert!(moved(&short), "{short:?}");
    for (_, key, at) in short {
        assert_eq!((key, at), (None, Some(1)));
    }
    assert_eq!(shadowed(), 5);
    assert_eq!(engine.shadow_kinds(1), [0; 4]);
    assert_eq!(host.sent(8, &talk), pinned);
    assert_eq!(shadowed(), 6);
}

/// A filter of a host's own build that opens a scope over the rows, as a
/// plugin's stage does. It keeps every row, and counts each open of its
/// scope.
#[derive(Debug)]
struct Shown(Arc<AtomicU32>);

impl Lifecycle for Shown {}

impl DecisionScope for Shown {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        self.0.fetch_add(1, atomic::Ordering::Relaxed);
    }

    fn close(&self) {}
}

impl Filter for Shown {
    fn name(&self) -> &'static str {
        "shown"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

/// A shadow whose profile shows its rows to a plugin decides behind a
/// request beside a match too. The call finds the request's binding once,
/// and that binding's shadow runs under its own open scope. Here prompts of
/// eight tokens or more are the first binding's, whose shadow profile holds
/// a stage that opens a scope over the rows, and every other request is
/// the second's, which names no shadow. Each long prompt is placed by its
/// binding's own profile and counts its shadow once, under the first
/// binding's position, and the shadow's stage counts one open of its scope.
/// A short prompt counts none and opens none. The live profiles hold no
/// stage with a scope, so every open is the shadow's.
#[test]
fn a_shadow_that_shows_its_rows_decides_behind_a_request_beside_a_match() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "long":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "seen":{"filter":["healthy","shown"],"pick":"random"},
          "short":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long","shadow":"seen"},
          {"match":{"model":"*"},"profile":"short"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let mut catalog = StageRegistry::builtin();
    let opens = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&opens);
    catalog
        .filter("shown", move || Box::new(Shown(Arc::clone(&counted))))
        .expect("a free name");
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed_by = |tokens: &[u32], id: &str| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").profile
    };
    let shadowed = || engine.shadow_kinds(0).iter().sum::<u64>();
    let opened = || opens.load(atomic::Ordering::Relaxed);
    for at in 1..=50 {
        assert_eq!(placed_by(&[7; 8], &format!("long-{at}")), "long");
        assert_eq!(shadowed(), at, "request {at}");
    }
    assert_eq!(opened(), 50);
    for at in 0..50 {
        assert_eq!(placed_by(&[7; 7], &format!("short-{at}")), "short");
    }
    assert_eq!(shadowed(), 50);
    assert_eq!(opened(), 50);
    assert_eq!(engine.shadow_kinds(1), [0; 4]);
}

/// A request beside a shadowed binding is named its holders from the rows
/// its own profile reads. Under a host that asks by the placing calls two
/// profiles of one model read rows of their own, and the host keeps a
/// table of holders for each. Here `indexed` takes prompts of 128 tokens
/// or more: the cache-aware policy reading the workers' cache events
/// alone, which no event reaches. The policy itself takes every other
/// request, later in the document, and its binding names a shadow that
/// reads no holder. A short prompt goes back to the worker it was sent to,
/// by the later table and the engine's record of sent prefixes, as with no
/// shadow beside it. Its shadow is counted once for each request, under
/// the later binding's position.
#[test]
fn a_request_beside_a_shadowed_binding_is_named_its_holders_from_its_profiles_own_rows() {
    use crate::{
        document::spec::{AffinitySource, ScoreSpec, ScoreStage, ShadowSpec},
        engine::{decision::OverlapSource, in_process::single::tests::keyed_by_block},
        tracking::TransportClass,
    };

    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let mut document = keyed_by_block(document);
    let rest = document.bindings[0].clone();
    let Some(ProfileNames::One(held)) = rest.profile.clone() else {
        panic!("expected one profile");
    };
    let mut indexed = document.profiles[&held].clone();
    for stage in &mut indexed.score {
        if let ScoreSpec::Params(ScoreStage::PrefixAffinity(params)) = stage {
            params.source = Some(AffinitySource::Index);
        }
    }
    document.profiles.insert("indexed".to_owned(), indexed);
    let plain = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let plain = serde_json::from_str(plain).expect("a profile");
    document.profiles.insert("plain".to_owned(), plain);
    document.bindings[0].matcher.prompt_tokens = serde_json::from_str(r#"{"min":128}"#).ok();
    assert!(document.bindings[0].matcher.prompt_tokens.is_some());
    document.bindings[0].profile = Some("indexed".into());
    document.bindings.push(rest);
    document.bindings[1].shadow = Some(ShadowSpec::Profile("plain".to_owned()));
    let sum = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &sum, &[]).expect("the sum takes it");
    assert_eq!(spec.engine().most_rows(), 2, "the later profile's rows");
    let engine = hosted(InProcess::new(spec));
    let members = PublishedList::new(pool(4));
    let short: Vec<u32> = (0..120).collect();
    // A short prompt, sent and ended: the profile's label, the worker, and
    // what the pick said that worker held.
    let place = || {
        let prompt = Prompt {
            tokens: Some(&short[..]),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let mut placed = engine.place(&request).expect("a placement");
        placed.sent(Side::Single);
        let read = (placed.profile, placed.id(), placed.overlap);
        placed.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        read
    };
    let (profile, holder, miss) = place();
    assert_eq!((profile, miss.blocks), (held.as_str(), 0));
    let (_, id, hit) = place();
    assert_eq!((id, hit.blocks), (holder, hit.of));
    assert_eq!(hit.source, OverlapSource::Predictor);
    assert_eq!(engine.shadow_kinds(1).iter().sum::<u64>(), 2);
    assert_eq!(engine.shadow_kinds(0), [0; 4]);
}
