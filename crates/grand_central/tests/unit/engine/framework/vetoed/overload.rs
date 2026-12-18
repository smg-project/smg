//! The rule for one list whose every worker is over its thresholds: the
//! steer, the binding's word that sheds, and what the rule leaves alone.

use super::*;
use crate::document::spec::{FilterStage, HasCapacityParams};

/// A pool over its thresholds on every worker is placed by the profile's
/// own picker: round robin turns through the three workers, where the
/// fewest in flight would take worker 1 each time.
#[test]
fn an_overloaded_pool_uses_round_robin() {
    let pool = [over(0, 3), over(1, 1), over(2, 2)];
    let engine = engine_of("round_robin", false);
    let mut firsts: Vec<u32> = (1..=3)
        .map(|seed| {
            let decision = decide(&engine, &facts(seed), &pool);
            let pick = decision.pick().expect("a pick");
            assert_eq!(pick.trace.lifted, LiftedVeto::Overload);
            assert_eq!(pick.trace.survivors.get(), Some(3));
            assert_eq!(pick.session_verdict, SessionVerdict::None);
            order(&decision)[0]
        })
        .collect();
    firsts.sort_unstable();
    assert_eq!(firsts, [0, 1, 2]);
}

/// A profile that scores by requests in flight still places by them past
/// the overload test: the positive control of the case above.
#[test]
fn an_overloaded_pool_uses_its_own_scores() {
    let pool = [over(0, 3), over(1, 1), over(2, 2)];
    let mut spec = PolicySpec::preset("round_robin").expect("the preset's form");
    for profile in spec.profiles.values_mut() {
        profile.score = vec!["least-requests".into()];
        profile.pick = PickSpec::Name("best".into());
    }
    let engine = spec.validate().expect("the document builds");
    for seed in 1..=4 {
        let decision = decide(&engine, &facts(seed), &pool);
        assert_eq!(order(&decision)[0], 1, "seed {seed}");
    }
}

/// `has-capacity` with `refuse_when_all_overloaded` sheds the same pool as
/// saturated with no overload block on the binding; written bare, it steers.
#[test]
fn a_profile_that_refuses_sheds_a_pool_over_on_every_worker() {
    let mut pool = [over(0, 3), over(1, 1)];
    for row in &mut pool {
        row.has_capacity = true;
    }
    let refusing = |refuse: Option<bool>| {
        let mut spec = PolicySpec::preset("round_robin").expect("the preset's form");
        let capacity = HasCapacityParams {
            refuse_when_all_overloaded: refuse,
            ..HasCapacityParams::default()
        };
        for profile in spec.profiles.values_mut() {
            profile.filter = vec![
                "healthy".into(),
                FilterStage::HasCapacity(capacity.clone()).into(),
            ];
        }
        spec.validate().expect("the document builds")
    };
    assert_eq!(
        shed_of(&decide(&refusing(Some(true)), &facts(1), &pool)),
        (ShedReason::Saturated, "not-overloaded")
    );
    for word in [None, Some(false)] {
        let decision = decide(&refusing(word), &facts(1), &pool);
        assert_eq!(decision.trace().lifted, LiftedVeto::Overload, "{word:?}");
    }
}

/// A document that states no binding takes the word of its one profile.
#[test]
fn a_document_with_no_binding_takes_its_profiles_refusal() {
    let mut pool = [over(0, 3), over(1, 1)];
    for row in &mut pool {
        row.has_capacity = true;
    }
    let mut spec = PolicySpec::preset("round_robin").expect("the preset's form");
    spec.bindings.clear();
    let capacity = HasCapacityParams {
        refuse_when_all_overloaded: Some(true),
        ..HasCapacityParams::default()
    };
    for profile in spec.profiles.values_mut() {
        profile.filter = vec![
            "healthy".into(),
            FilterStage::HasCapacity(capacity.clone()).into(),
        ];
    }
    let engine = spec.validate().expect("the document builds");
    assert_eq!(
        shed_of(&decide(&engine, &facts(1), &pool)),
        (ShedReason::Saturated, "not-overloaded")
    );
}

fn check_overloaded(decision: &Decision, sheds: bool, binding: &str) {
    assert_eq!(decision.pick().is_none(), sheds, "{binding}");
    if sheds {
        assert_eq!(shed_of(decision), (ShedReason::Saturated, "not-overloaded"));
    } else {
        assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
    }
}

#[test]
fn a_shadow_uses_the_overload_rule_it_would_have_if_promoted() {
    let mut row = over(0, 1);
    row.has_capacity = true;
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    for (binding, live_sheds, shadow_sheds) in [
        ("profile: bare, shadow: refuse", false, true),
        ("profile: refuse, shadow: bare", true, false),
        ("profile: steer, shadow: refuse", false, true),
        ("profile: refuse, shadow: steer", true, false),
        ("profile: bare, shadow: steer", false, false),
        (
            "profile: bare, shadow: other, canary: { profile: refuse, percent: 5 }",
            true,
            true,
        ),
        (
            "profile: other, shadow: bare, overload: { shed_when_all_vetoed: true }",
            true,
            true,
        ),
    ] {
        let check = |spec: &PolicySpec, req: RequestFacts<'_>| {
            let engine = spec.validate().expect(binding);
            let scratch = &mut Scratch::new();
            let live = engine.decide_keeping(&req, &pool, &[row], &cx, scratch);
            let shadow = engine
                .shadow(&req, &pool, &[row], &cx, scratch)
                .expect("the shadow runs");
            check_overloaded(&live, live_sheds, binding);
            check_overloaded(&shadow, shadow_sheds, binding);
        };
        let mut spec = capacity_spec(binding);
        check(&spec, facts(1));
        for profile in spec.profiles.values_mut() {
            profile.score = vec!["consistent-hash".into()];
            profile.pick = PickSpec::Name("best".into());
        }
        check(&spec, keyed("k1"));
    }
}

#[test]
fn conflicting_explicit_refusals_fail_at_load_in_each_binding() {
    for binding in [
        "profile: refuse, canary: { profile: steer, percent: 5 }",
        "plan: pd-pair, profile: { prefill: steer, decode: refuse }",
        "plan: epd, profile: { prefill: bare, decode: refuse, encode: steer }",
        "plan: pd-pair, profile: { prefill: bare, decode: other }, \
         shadow: { prefill: steer, decode: refuse }",
        "plan: pd-pair, profile: { prefill: bare, decode: refuse }, shadow: { prefill: steer }",
        "plan: epd, profile: { prefill: bare, decode: other, encode: refuse }, \
         shadow: { prefill: steer }",
        "profile: bare, shadow: refuse, canary: { profile: steer, percent: 5 }",
        "profile: other, shadow: steer, overload: { shed_when_all_vetoed: true }",
    ] {
        let error = capacity_spec(binding).validate().expect_err(binding);
        assert_eq!(
            error.field_path(),
            "profiles.steer.filter[1].has-capacity.refuse_when_all_overloaded",
            "{binding}"
        );
    }
}

#[test]
fn a_later_decode_cannot_change_its_pairs_overload_rule() {
    let catalog = StageRegistry::builtin().following_first_decisions();
    let canary = ", canary: { profile: { decode: refuse }, percent: 5 }";
    for (plan, first, extra, later, shared, agrees) in [
        ("pd-pair", "refuse", "", "bare", true, false),
        ("pd-pair", "steer", "", "refuse", true, false),
        ("pd-pair", "bare", canary, "bare", true, false),
        ("pd-pair", "bare", canary, "refuse", true, true),
        ("pd-pair", "steer", "", "bare", true, true),
        ("pd-pair", "refuse", "", "bare", false, true),
        ("epd", "bare", "", "refuse", true, false),
        ("epd", "refuse", "", "refuse", true, true),
    ] {
        let side = if plan == "epd" { "encode" } else { "decode" };
        let pair = |profile: &str| {
            let decode = if plan == "epd" { ", decode: bare" } else { "" };
            format!("plan: {plan}, profile: {{ prefill: bare, {side}: {profile}{decode} }}")
        };
        let model = if shared { "m" } else { "other" };
        let mut spec = capacity_spec("profile: bare");
        let bindings = format!(
            "- {{ match: {{ model: m, prompt_tokens: {{ min: 8 }} }}, {}{extra} }}\n\
             - {{ match: {{ model: {model} }}, {} }}",
            pair(first),
            pair(later)
        );
        spec.bindings = serde_yaml::from_str(&bindings).expect("two bindings");
        let checked = spec.validate_in(&catalog, &[]).err();
        let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).err();
        for result in [checked, applied] {
            let path = result.as_ref().map(|error| error.field_path());
            assert_eq!(
                path.as_deref(),
                (!agrees).then_some("bindings[1].profile"),
                "{bindings}: {result:?}"
            );
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn pairs_share_the_rule_after_allowed_overrides_are_resolved() {
    let catalog = StageRegistry::builtin().naming_profiles();
    for (second, agrees) in [("bare", false), ("refuse", true)] {
        let mut spec = capacity_spec(&format!(
            "plan: pd-pair, profile: {{ prefill: bare, decode: {second} }}"
        ));
        spec.profiles.remove("steer");
        let first = "{ match: { model: m, prompt_tokens: { min: 8 } }, plan: pd-pair, \
                     profile: { prefill: bare, decode: bare }, override: allowed }";
        spec.bindings
            .insert(0, serde_yaml::from_str(first).expect("a pair"));
        let built = AppliedSpec::validate_in(&spec, &catalog, &[]);
        if agrees {
            let mut applied = built.expect("both bindings refuse");
            assert!(applied
                .take_named()
                .iter()
                .any(|entry| entry.name.as_ref() == "refuse"));
        } else {
            assert_eq!(
                built.expect_err("two different rules").field_path(),
                "bindings[1].profile"
            );
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_binding_shares_its_refusal_with_the_profiles_a_request_can_name() {
    let naming = StageRegistry::builtin().naming_profiles();
    let spec = capacity_spec("profile: bare, override: allowed");
    let conflict = spec
        .validate_in(&naming, &[])
        .expect_err("opposite settings");
    assert_eq!(
        conflict.field_path(),
        "profiles.steer.filter[1].has-capacity.refuse_when_all_overloaded"
    );
    let mut row = over(0, 1);
    row.has_capacity = true;
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    for (binding, count, sheds, shadow_sheds) in [
        ("profile: bare, override: allowed", 3, true, None),
        ("profile: refuse, override: allowed", 3, true, None),
        (
            "profile: bare, override: allowed, shadow: refuse",
            2,
            false,
            Some(true),
        ),
        (
            "profile: refuse, override: allowed, shadow: bare",
            2,
            true,
            Some(false),
        ),
    ] {
        let mut spec = capacity_spec(binding);
        spec.profiles.remove("steer");
        let mut applied = AppliedSpec::validate_in(&spec, &naming, &[]).expect("one setting");
        let named = applied.take_named();
        assert_eq!(named.len(), count, "{binding}");
        for profile in named {
            let engine = profile.spec.as_ref().unwrap_or(&applied).engine();
            let scratch = &mut Scratch::new();
            let decision = engine.decide_keeping(&req, &pool, &[row], &cx, scratch);
            check_overloaded(&decision, sheds, binding);
            let shadow = engine.shadow(&req, &pool, &[row], &cx, scratch);
            assert_eq!(shadow.is_some(), shadow_sheds.is_some(), "{binding}");
            if let Some((shadow, sheds)) = shadow.zip(shadow_sheds) {
                check_overloaded(&shadow, sheds, binding);
            }
        }
    }
}

#[cfg(feature = "in-process")]
fn check_promotion(engine: &Engine, shadow_sheds: bool, case: &str) {
    let mut row = over(0, 1);
    row.has_capacity = true;
    let (req, pool, cx) = (facts(1), PoolFacts::default(), Constraints::default());
    let scratch = &mut Scratch::new();
    let live = engine.decide_keeping(&req, &pool, &[row], &cx, scratch);
    let shadow = engine
        .shadow(&req, &pool, &[row], &cx, scratch)
        .expect(case);
    check_overloaded(&live, true, case);
    check_overloaded(&shadow, shadow_sheds, case);
}

#[cfg(feature = "in-process")]
#[test]
fn a_shadow_counts_the_overrides_left_after_promotion() {
    let catalog = StageRegistry::builtin().naming_profiles();
    for (other, retained) in [
        ("profile: other", false),
        ("profile: refuse", true),
        (
            "profile: other, canary: { profile: refuse, percent: 5 }",
            true,
        ),
    ] {
        for shadow in ["bare", "steer"] {
            let mut spec = capacity_spec(&format!(
                "profile: refuse, shadow: {shadow}, override: allowed"
            ));
            if shadow == "bare" {
                spec.profiles.remove("steer");
            }
            let binding = format!("{{ match: {{ model: legacy }}, {other} }}");
            spec.bindings
                .insert(0, serde_yaml::from_str(&binding).expect("another binding"));
            let built = spec.validate_in(&catalog, &[]);
            if retained && shadow == "steer" {
                assert_eq!(
                    built.expect_err(other).field_path(),
                    "profiles.refuse.filter[1].has-capacity.refuse_when_all_overloaded"
                );
                continue;
            }
            check_promotion(&built.expect(other), retained, other);
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn the_one_judgment_of_an_override_decides_both_its_installation_and_the_binding_rule() {
    use crate::document::spec::{ProfileNames, SpecError};

    for (accepts, digested) in [(false, false), (true, false), (false, true), (true, true)] {
        let checks = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&checks);
        let catalog = StageRegistry::builtin()
            .naming_profiles()
            .judged_by(move |doc| {
                let profile = &doc.bindings[0].profile;
                if matches!(profile, Some(ProfileNames::One(name)) if name == "refuse") {
                    let first = seen.fetch_add(1, Ordering::Relaxed) == 0;
                    if first != accepts {
                        return Err(SpecError::Kind("refused override".into()));
                    }
                }
                Ok(())
            });
        let mut spec = capacity_spec("profile: bare, override: allowed");
        spec.profiles.remove("steer");
        let mut applied = if digested {
            let digest = spec.digest().expect("the submitted revision");
            AppliedSpec::validate_digested(&spec, digest, &catalog, &[])
        } else {
            AppliedSpec::validate_in(&spec, &catalog, &[])
        }
        .expect("valid binding");
        let mut row = over(0, 1);
        row.has_capacity = true;
        let named = applied.take_named();
        assert_eq!(checks.load(Ordering::Relaxed), 1);
        assert_eq!(named.len(), 2 + usize::from(accepts));
        assert_eq!(named.iter().any(|n| n.name.as_ref() == "refuse"), accepts);
        for name in named {
            let engine = name.spec.as_ref().unwrap_or(&applied).engine();
            check_overloaded(&decide(engine, &facts(1), &[row]), accepts, &name.name);
        }
    }
}

#[cfg(all(
    feature = "in-process",
    feature = "operator",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn an_audit_uses_only_overrides_present_in_the_audited_revision() {
    use crate::{
        document::operator::{spec_store::SpecStore, DocumentManager, Format},
        store::MemoryStore,
    };

    let revision = |profile: &str, spare: bool, legacy: Option<&str>| {
        let mut spec = capacity_spec("profile: chat, override: allowed");
        spec.generation = 0;
        let examples = std::mem::take(&mut spec.profiles);
        spec.profiles
            .insert("chat".into(), examples[profile].clone());
        if spare {
            spec.profiles
                .insert("spare".into(), examples["refuse"].clone());
        }
        if let Some(name) = legacy {
            let binding = format!("{{ match: {{ model: legacy }}, profile: {name} }}");
            spec.bindings
                .insert(0, serde_yaml::from_str(&binding).expect("a second binding"));
        }
        serde_yaml::to_string(&spec)
            .expect("a revision")
            .into_bytes()
    };
    let dir = tempfile::tempdir().expect("a spec directory");
    let store = Arc::new(MemoryStore::new());
    let catalog = Arc::new(StageRegistry::builtin().naming_profiles());
    let manager = DocumentManager::new(Arc::clone(&store), Arc::clone(&catalog), Vec::new());
    let files = SpecStore::open(dir.path().to_owned()).expect("a spec store");
    manager
        .bind_store(files, || false)
        .expect("the store binds");
    let enforce = |live| {
        manager
            .enforce("", live, Format::Yaml)
            .expect("no guard")
            .ran
            .expect("standing revision");
    };
    let check = |profile: &str, spare, legacy: Option<&str>, expected: &[&str]| {
        let audit = manager
            .audit("", revision(profile, spare, legacy), Format::Yaml)
            .expect("no guard")
            .ran;
        if profile == "steer" && spare {
            assert_eq!(
                audit.expect_err("conflicting overrides").field_path(),
                "profiles.spare.filter[1].has-capacity.refuse_when_all_overloaded"
            );
            return;
        }
        audit.expect("the two revisions validate independently");
        check_promotion(store.snapshot().spec().engine(), spare, profile);
        let held = manager.document(0).expect("the composed revision");
        let spec = held.format.read(&held.document).expect("a saved audit");
        let mut applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("a reload");
        check_promotion(applied.engine(), spare, profile);
        let named = applied.take_named();
        let live: Vec<_> = named.iter().map(|entry| entry.name.as_ref()).collect();
        assert_eq!(live, expected, "only standing names are public");
    };
    let both = &["chat", "spare"];
    enforce(revision("bare", true, None));
    for profile in ["steer", "other"] {
        for spare in [false, true] {
            check(profile, spare, None, both);
        }
    }
    for had_spare in [false, true] {
        let expected: &[&str] = if had_spare { both } else { &["chat"] };
        enforce(revision("refuse", had_spare, Some("chat")));
        check("bare", true, Some("spare"), expected);
        check("bare", false, Some("chat"), expected);
    }
}

#[cfg(feature = "in-process")]
#[test]
fn an_audit_resolves_overrides_among_the_profiles_of_each_revision() {
    let catalog = StageRegistry::builtin().naming_profiles();
    let mut row = over(0, 1);
    row.has_capacity = true;
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let same = ["chat", "batch"];
    let renamed = ["new-chat", "new-batch"];
    let still_bound = "- {match: {model: legacy}, profile: chat}\n";
    for (live, audit, names, unchanged, [live_sheds, shadow_sheds]) in [
        (
            ["refuse", "refuse"],
            ["bare", "bare"],
            same,
            "",
            [true, false],
        ),
        (
            ["bare", "bare"],
            ["refuse", "other"],
            same,
            "",
            [false, true],
        ),
        (
            ["bare", "refuse"],
            ["steer", "bare"],
            same,
            "",
            [true, false],
        ),
        (
            ["refuse", "refuse"],
            ["bare", "bare"],
            renamed,
            "",
            [true, false],
        ),
        (
            ["refuse", "refuse"],
            ["bare", "bare"],
            renamed,
            still_bound,
            [true, true],
        ),
    ] {
        let mut spec = capacity_spec("profile: bare");
        let profiles = std::mem::take(&mut spec.profiles);
        for (i, name) in ["chat", "batch"].into_iter().enumerate() {
            spec.profiles.insert(name.into(), profiles[live[i]].clone());
            spec.profiles
                .insert(format!("audit/{}", names[i]), profiles[audit[i]].clone());
        }
        let [chat, batch] = names;
        spec.bindings = serde_yaml::from_str(&format!(
            "{unchanged}- {{match: {{model: chat}}, profile: chat, shadow: audit/{chat}, override: allowed}}\n\
             - {{match: {{model: '*'}}, profile: batch, shadow: audit/{batch}, override: allowed}}"
        ))
        .expect("two bindings with audited profiles");
        let engine = spec.validate_in(&catalog, &[]).expect("valid revisions");
        for model in ["chat", "batch"] {
            let req = RequestFacts { model, ..facts(1) };
            let scratch = &mut Scratch::new();
            let live = engine.decide_keeping(&req, &pool, &[row], &cx, scratch);
            let shadow = engine
                .shadow(&req, &pool, &[row], &cx, scratch)
                .expect("an audit");
            check_overloaded(&live, live_sheds, model);
            check_overloaded(&shadow, shadow_sheds, model);
        }
    }
}

/// Rows: each revision's profiles and its `legacy` and pair prefill names, then each shadow's rule.
/// The host refuses a document that binds an audit's name live, which no operator can write.
#[cfg(all(
    feature = "in-process",
    feature = "operator",
    any(target_os = "linux", target_os = "macos")
))]
#[test]
fn an_audits_shadow_takes_each_bindings_rule_from_the_audited_revision() {
    use crate::{
        document::{
            operator::{spec_store::SpecStore, DocumentManager, Format},
            spec::{ProfileNames, SpecError},
        },
        engine::framework::vetoed::AllVetoed,
        store::MemoryStore,
    };

    let profile =
        |capacity: &str, pick: &str| format!("{{ filter: [healthy, {capacity}], pick: {pick} }}");
    let says = |refuses| format!("{{has-capacity: {{refuse_when_all_overloaded: {refuses}}}}}");
    let bare = profile("has-capacity", "round-robin");
    let random = profile("has-capacity", "random");
    let refuse = profile(&says(true), "round-robin");
    let steer = profile(&says(false), "round-robin");
    // `manual` cannot be named on both sides: the sessions rule covers the prefill alone.
    let manual_refuse = profile(&says(true), "manual");
    let manual_steer = profile(&says(false), "manual");
    let revision = |profiles: &[(&str, &String)], [legacy, prefill]: [&str; 2]| {
        let profiles: String = profiles
            .iter()
            .map(|(name, profile)| format!("  {name}: {profile}\n"))
            .collect();
        format!(
            "apiVersion: smg.policy/v1\ngeneration: 0\nview: {{ headers: [x-session-id] }}\n\
             sessions:\n  sticky: {{ sticky_header: x-session-id, sides: [prefill] }}\n\
             profiles:\n{profiles}bindings:\n  - {{ match: {{ model: legacy }}, profile: {legacy} }}\n  \
             - {{ match: {{ model: \"*\" }}, plan: pd-pair, sessions: sticky, override: allowed, \
             profile: {{ prefill: {prefill}, decode: dec }} }}\n"
        )
    };
    let dir = tempfile::tempdir().expect("a spec directory");
    let store = Arc::new(MemoryStore::new());
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .judged_by(|document| {
            let bound = document
                .bindings
                .iter()
                .flat_map(|binding| &binding.profile);
            match bound
                .flat_map(ProfileNames::names)
                .find(|name| name.starts_with("audit/"))
            {
                Some(name) => Err(SpecError::Kind(format!("{name} bound live"))),
                None => Ok(()),
            }
        });
    let catalog = Arc::new(catalog);
    let manager = DocumentManager::new(Arc::clone(&store), Arc::clone(&catalog), Vec::new());
    let files = SpecStore::open(dir.path().to_owned()).expect("a spec store");
    manager
        .bind_store(files, || false)
        .expect("the store binds");
    let live_rules = |engine: &Engine| -> Vec<AllVetoed> {
        engine.bindings.iter().map(|entry| entry.vetoed).collect()
    };
    let rule = |sheds| {
        if sheds {
            AllVetoed::Shed
        } else {
            AllVetoed::Steer
        }
    };
    let renaming = |renamed, dec, shared| [("renamed", renamed), ("dec", dec), ("shared", shared)];
    let (renames, stops) = (["shared", "renamed"], ["shared", "stop"]);
    for (standing, held, audited, audits, sheds) in [
        (
            &[("shared", &bare), ("dec", &bare)][..],
            ["shared"; 2],
            &renaming(&bare, &steer, &manual_refuse)[..],
            renames,
            [true, false],
        ),
        (
            &[("shared", &bare), ("dec", &bare)][..],
            ["shared"; 2],
            &renaming(&bare, &random, &refuse)[..],
            renames,
            [true, true],
        ),
        (
            &[("shared", &refuse), ("dec", &bare)][..],
            ["shared"; 2],
            &renaming(&refuse, &random, &manual_steer)[..],
            renames,
            [false, true],
        ),
        (
            &[("shared", &bare), ("dec", &bare), ("spare", &refuse)][..],
            ["shared"; 2],
            &renaming(&bare, &steer, &random)[..],
            renames,
            [false, false],
        ),
        (
            &[("shared", &bare), ("dec", &bare), ("stop", &refuse)][..],
            stops,
            &[
                ("kept", &bare),
                ("shared", &random),
                ("dec", &bare),
                ("stop", &refuse),
            ][..],
            ["kept", "shared"],
            [false, true],
        ),
        (
            &[("shared", &bare), ("dec", &bare), ("stop", &refuse)][..],
            stops,
            &[("shared", &bare), ("dec", &bare), ("stop", &refuse)][..],
            ["shared"; 2],
            [false, true],
        ),
    ] {
        manager
            .enforce("", revision(standing, held).into_bytes(), Format::Yaml)
            .expect("no guard")
            .ran
            .expect("the standing revision");
        let audited = revision(audited, audits);
        let alone: PolicySpec = serde_yaml::from_str(&audited).expect("a revision");
        let lives = live_rules(&alone.validate_in(&catalog, &[]).expect("a valid revision"));
        manager
            .audit("", audited.clone().into_bytes(), Format::Yaml)
            .expect("no guard")
            .ran
            .expect(&audited);
        let composed = store.snapshot();
        let shadow_rules = composed.spec().engine().shadow_rules.iter();
        let shadows: Vec<_> = shadow_rules.map(|rule| rule.1).collect();
        assert_eq!(shadows, lives, "{audited}");
        assert_eq!(shadows, sheds.map(rule), "{audited}");
    }
}

/// Under the binding's word the same pool is shed as saturated, by the
/// overload filter's name.
#[test]
fn the_same_pool_is_shed_as_saturated_under_the_bindings_word() {
    let pool = [over(0, 3), over(1, 1), over(2, 2)];
    for preset in ["random", "round_robin", "least_load", "manual"] {
        let decision = decide(&engine_of(preset, true), &facts(1), &pool);
        assert_eq!(
            shed_of(&decision),
            (ShedReason::Saturated, "not-overloaded"),
            "{preset}"
        );
    }
}

#[test]
fn a_single_encode_item_requires_a_compatible_slot_to_report_overload() {
    let engine =
        capacity_spec("plan: epd, profile: { prefill: bare, decode: bare, encode: refuse }")
            .validate()
            .expect("an encode profile that refuses overload");
    let item = RequestFacts {
        phase: Phase::Encode,
        ..facts(1)
    };
    for (compatible, slot, healthy, stalled, reason, stage) in [
        (
            true,
            true,
            true,
            false,
            ShedReason::Saturated,
            "not-overloaded",
        ),
        (
            true,
            true,
            true,
            true,
            ShedReason::Saturated,
            "not-overloaded",
        ),
        (
            true,
            false,
            true,
            false,
            ShedReason::NoEndpoints,
            "has-capacity",
        ),
        (true, true, false, false, ShedReason::NoEndpoints, "healthy"),
        (
            false,
            true,
            true,
            false,
            ShedReason::NoEndpoints,
            "ec-compatible",
        ),
    ] {
        let mut encoder = over(0, 1);
        encoder.ec_compatible = compatible;
        encoder.has_capacity = slot;
        encoder.health.healthy = healthy;
        encoder.health.stalled = stalled;
        assert_eq!(
            shed_of(&decide(&engine, &item, &[encoder])),
            (reason, stage)
        );
    }
}

#[test]
fn the_fold_and_the_stages_apply_only_the_declared_filters() {
    use crate::engine::framework::FOLD_LEAD;

    for (filters, checks_health) in [
        (&["not-overloaded"][..], false),
        (&["not-overloaded", "has-capacity"][..], false),
        (&["has-capacity", "not-overloaded"][..], false),
        (&["healthy", "not-overloaded"][..], true),
        (&["not-overloaded", "healthy"][..], true),
    ] {
        let engine = engine_filtering(filters, true);
        for free in [0, FOLD_LEAD] {
            let mut pool: Vec<_> = (0..=FOLD_LEAD as u32).map(|i| over(i, 0)).collect();
            pool[free].has_capacity = true;
            pool[free].health.overloaded = false;
            pool[free].health.breaker_open = true;
            let decision = decide(&engine, &facts(1), &pool);
            if checks_health {
                assert_eq!(
                    shed_of(&decision),
                    (ShedReason::Saturated, "not-overloaded"),
                    "{filters:?}, free at {free}"
                );
            } else {
                let picked = decision.pick().and_then(|pick| pick.targets.first());
                assert_eq!(
                    picked.map(|target| target.position),
                    Some(pool[free].position),
                    "{filters:?}, free at {free}"
                );
            }
        }
    }
}

#[test]
fn holds_at_a_few_places_survive_the_liveness_pass() {
    let mut pool: Vec<_> = (0..512).map(|i| over(i, 0)).collect();
    pool[511].health.overloaded = false;
    let first = &[0][..];
    let last = &[511][..];
    let both = &[0, 511][..];
    let unavailable = Some((ShedReason::NoEndpoints, "healthy"));
    let saturated = Some((ShedReason::Saturated, "not-overloaded"));
    for filters in [["not-overloaded", "healthy"], ["healthy", "not-overloaded"]] {
        let engine = engine_filtering(&filters, true);
        let mut scratch = Scratch::new();
        for (places, stalled, held, shed) in [
            (last, last, last, unavailable),
            (first, first, first, unavailable),
            (both, last, last, saturated),
            (both, both, last, saturated),
            (both, last, &[][..], None),
            (both, both, &[][..], None),
        ] {
            let cx = Constraints {
                stalled,
                held,
                places: Some(places),
                ..Constraints::default()
            };
            let decision =
                engine.decide(&facts(1), &PoolFacts::default(), &pool, &cx, &mut scratch);
            if let Some(expected) = shed {
                assert_eq!(shed_of(&decision), expected, "{filters:?}, {cx:?}");
            } else {
                assert_eq!(order(&decision), last, "{filters:?}, {cx:?}");
                assert_eq!(decision.trace().lifted, LiftedVeto::Liveness);
            }
        }
    }
}

const HARD_FILTER_ORDERS: [[&str; 3]; 6] = [
    ["healthy", "not-overloaded", "has-capacity"],
    ["healthy", "has-capacity", "not-overloaded"],
    ["not-overloaded", "healthy", "has-capacity"],
    ["not-overloaded", "has-capacity", "healthy"],
    ["has-capacity", "healthy", "not-overloaded"],
    ["has-capacity", "not-overloaded", "healthy"],
];

#[test]
fn strict_capacity_names_overload_in_every_filter_order() {
    for filters in HARD_FILTER_ORDERS {
        let engine = engine_filtering(&filters, true);
        let mut pool = [over(0, 4), over(1, 1)];
        assert_eq!(
            shed_of(&decide(&engine, &facts(1), &pool)),
            (ShedReason::NoEndpoints, "has-capacity"),
            "{filters:?}"
        );
        for row in &mut pool {
            row.has_capacity = true;
        }
        assert_eq!(
            shed_of(&decide(&engine, &facts(1), &pool)),
            (ShedReason::Saturated, "not-overloaded"),
            "{filters:?}"
        );
        pool[1].health.stalled = true;
        for room in [true, false] {
            pool[0].has_capacity = room;
            pool[1].health.overloaded = true;
            assert_eq!(
                shed_of(&decide(&engine, &facts(1), &pool)),
                (ShedReason::Saturated, "not-overloaded"),
                "{filters:?}, capacity on first={room}"
            );
            pool[1].health.overloaded = false;
            let live = decide(&engine, &facts(1), &pool);
            assert_eq!(order(&live), [1], "{filters:?}, capacity on first={room}");
            assert_eq!(live.trace().lifted, LiftedVeto::Liveness);
        }
    }
}

/// A host's own hard filter that keeps the first row alone.
#[derive(Debug)]
struct FirstOnly;

impl Filter for FirstOnly {
    fn name(&self) -> &'static str {
        "first-only"
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        row.position == 0
    }
}

/// Under the binding's word a pool is saturated only where the overload veto
/// alone refuses every worker the other hard filters keep, in every order,
/// with the veto listed once or again last.
#[test]
fn a_shed_is_saturated_only_where_the_overload_veto_alone_refuses_every_worker() {
    let free = |position| {
        let mut row = over(position, 0);
        row.health.overloaded = false;
        row
    };
    let blocked = |mut row: Candidate| {
        row.health.breaker_open = true;
        row
    };
    let doubted = |mut row: Candidate| {
        row.health.stalled = true;
        row
    };
    let unavailable = Some(ShedReason::NoEndpoints);
    let saturated = Some(ShedReason::Saturated);
    // Row 0 is the one row the host's filter keeps; `None` is the liveness pick of it.
    let cases = [
        ([blocked(free(0)), over(1, 0)], unavailable),
        ([blocked(over(0, 0)), over(1, 0)], unavailable),
        ([over(0, 0), blocked(free(1))], saturated),
        ([doubted(over(0, 0)), free(1)], saturated),
        ([doubted(free(0)), over(1, 0)], None),
    ];
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let listed_again = orders.map(|[first, second, third]| vec![first, second, third, 0]);
    for stages in orders.map(Vec::from).into_iter().chain(listed_again) {
        let filters: Vec<Box<dyn Filter>> = stages
            .iter()
            .map(|stage| -> Box<dyn Filter> {
                match stage {
                    0 => Box::new(NotOverloaded),
                    1 => Box::new(FirstOnly),
                    _ => Box::new(Healthy),
                }
            })
            .collect();
        let names: Vec<_> = filters.iter().map(|filter| filter.name()).collect();
        let profile = Profile {
            name: "host".into(),
            filters,
            scorers: vec![],
            picker: Box::new(Best),
        };
        let binding = Binding {
            model: "*".into(),
            plan: Plan::Single,
            profile: 0,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        };
        let mut engine = Engine::new(vec![profile], vec![binding], 1, Needs::default());
        engine.shed_when_all_vetoed(0);
        for (pool, expected) in &cases {
            let decision = decide(&engine, &facts(1), pool);
            match expected {
                Some(reason) => {
                    let (shed, stage) = shed_of(&decision);
                    assert_eq!(shed, *reason, "{names:?}, {pool:?}");
                    if shed == ShedReason::Saturated {
                        assert_eq!(stage, "not-overloaded", "{names:?}");
                    }
                }
                None => {
                    assert_eq!(order(&decision), [0], "{names:?}");
                    assert_eq!(decision.trace().lifted, LiftedVeto::Liveness);
                }
            }
        }
    }
}

/// The overload lift leaves the slot check in force in either filter order.
#[test]
fn a_hard_filter_behind_the_veto_does_not_hide_an_all_vetoed_pool() {
    let mut pool = [over(0, 4), over(1, 0)];
    pool[0].has_capacity = true;
    pool[1].health.overloaded = false;
    let behind = ["healthy", "not-overloaded", "has-capacity", "not-tried"];
    let ahead = ["healthy", "has-capacity", "not-overloaded", "not-tried"];
    for filters in [behind, ahead] {
        let decision = decide(&engine_filtering(&filters, false), &facts(1), &pool);
        assert_eq!(order(&decision), vec![0], "{filters:?}");
        let decision = decide(&engine_filtering(&filters, true), &facts(1), &pool);
        assert_eq!(
            shed_of(&decision),
            (ShedReason::Saturated, "not-overloaded")
        );
    }
    pool[0].has_capacity = false;
    for filters in [behind, ahead] {
        for strict in [true, false] {
            let decision = decide(&engine_filtering(&filters, strict), &facts(1), &pool);
            assert_eq!(
                shed_of(&decision),
                (ShedReason::NoEndpoints, "has-capacity"),
                "{filters:?}"
            );
        }
    }
    // Every worker over its thresholds and none with a slot: the veto
    // empties the first pass, the later filter empties the second, and
    // the shed names that filter, not the veto.
    pool[1].health.overloaded = true;
    assert_eq!(
        shed_of(&decide(&engine_filtering(&behind, false), &facts(1), &pool)),
        (ShedReason::NoEndpoints, "has-capacity")
    );
}

/// The law the example above is one instance of: the overload veto is the
/// one filter that steps aside, so the pool is what the hard filters keep
/// less the vetoed, or what the hard filters keep when that leaves
/// nobody. Under every order of three hard filters (one of them the
/// veto) the steer is the same two workers, fewest in flight first; and
/// with one usable worker under its thresholds every order picks it.
#[test]
fn the_pick_is_the_same_under_every_order_of_the_hard_filters() {
    // Usable and over its thresholds: rows 0 and 3. Row 1 is free with no
    // slot; row 2 is free with a slot and draining.
    let mut pool = [over(0, 4), over(1, 0), over(2, 0), over(3, 6)];
    pool[0].has_capacity = true;
    pool[1].health.overloaded = false;
    pool[2].health.overloaded = false;
    pool[2].has_capacity = true;
    pool[2].health.draining = true;
    pool[3].has_capacity = true;
    for hard in HARD_FILTER_ORDERS {
        let filters = [hard[0], hard[1], hard[2], "not-tried"];
        let engine = engine_filtering(&filters, false);
        for seed in 1..=4 {
            let decision = decide(&engine, &facts(seed), &pool);
            assert_eq!(order(&decision), vec![0, 3], "{hard:?}, seed {seed}");
        }
    }
    // Row 1 gains a slot: one usable worker under its thresholds.
    pool[1].has_capacity = true;
    for hard in HARD_FILTER_ORDERS {
        let filters = [hard[0], hard[1], hard[2], "not-tried"];
        let decision = decide(&engine_filtering(&filters, false), &facts(1), &pool);
        assert_eq!(order(&decision), vec![1], "{hard:?}");
    }
}

/// Equal counts are one tie, drawn by the decision's seed over the tied
/// rows alone: a row that holds more is never drawn.
#[test]
fn a_tie_is_drawn_by_the_seed_over_the_tied_rows_alone() {
    let engine = by_load(false);
    let pool = [over(0, 2), over(1, 2), over(2, 5)];
    let mut firsts = [0u32; 3];
    for seed in 1..=600 {
        let first = order(&decide(&engine, &facts(seed), &pool))[0];
        firsts[first as usize] += 1;
    }
    assert_eq!(firsts[2], 0, "{firsts:?}");
    assert!(firsts[0] > 200 && firsts[1] > 200, "{firsts:?}");
}

/// A worker that is down, draining or behind an open breaker is not
/// usable: it is never the steer, however few requests it holds. A
/// doubted worker is the last to be taken, once no worker over its
/// thresholds alone is left.
#[test]
fn a_worker_another_veto_refuses_is_never_the_steer() {
    let engine = engine_of("least_load", false);
    let mut pool = [over(0, 0), over(1, 0), over(2, 0), over(3, 0), over(4, 7)];
    pool[0].health.healthy = false;
    pool[1].health.draining = true;
    pool[2].health.stalled = true;
    pool[3].health.breaker_open = true;
    assert_eq!(order(&decide(&engine, &facts(1), &pool)), vec![4]);
    // With no worker over its thresholds alone the doubted one is taken.
    pool[4].health.healthy = false;
    assert_eq!(order(&decide(&engine, &facts(1), &pool)), vec![2]);
    // With no usable row left the stage that refused them names the shed.
    pool[2].health.healthy = false;
    assert_eq!(
        shed_of(&decide(&engine, &facts(1), &pool)),
        (ShedReason::NoEndpoints, "healthy")
    );
}

/// A worker under its thresholds takes the request by the profile's own
/// stages: the rule runs only when the overload filter leaves nobody.
#[test]
fn a_worker_under_its_thresholds_keeps_the_profiles_own_pick() {
    let engine = engine_of("passthrough", false);
    let mut pool = [over(0, 0), over(1, 9), over(2, 0)];
    pool[1].health.overloaded = false;
    assert_eq!(order(&decide(&engine, &facts(1), &pool))[0], 1);
}

/// The retry's tried list does not narrow the steer: a worker an earlier
/// attempt tried is taken again when it holds the fewest requests.
#[test]
fn a_tried_worker_is_taken_again_when_it_holds_the_fewest() {
    let engine = by_load(false);
    let pool = [over(0, 3), over(1, 1), over(2, 2)];
    let tried = [WorkerId(101)];
    let retry = RequestFacts {
        tried: &tried,
        attempt: 1,
        ..facts(1)
    };
    assert_eq!(order(&decide(&engine, &retry, &pool)), vec![1, 2, 0]);
}

/// The host's list of workers it just failed to reach stays in the
/// lifted pass: the steer passes over such a worker while another usable
/// one stands, whatever it holds, and takes it as the last resort.
#[test]
fn a_worker_the_host_failed_to_reach_is_the_steers_last_resort() {
    let engine = by_load(false);
    let pool = [over(0, 3), over(1, 1), over(2, 2)];
    let steer = |unreachable: &[WorkerId]| {
        let cx = Constraints {
            excluded: unreachable,
            ..Constraints::default()
        };
        let decision = engine.decide(
            &facts(1),
            &PoolFacts::default(),
            &pool,
            &cx,
            &mut Scratch::new(),
        );
        order(&decision)
    };
    assert_eq!(steer(&[WorkerId(101)]), vec![2, 0]);
    assert_eq!(steer(&[WorkerId(101), WorkerId(102)]), vec![0]);
    let every = [WorkerId(100), WorkerId(101), WorkerId(102)];
    assert_eq!(steer(&every), vec![1, 2, 0]);
}

/// Under every preset a retry is steered past the workers its host
/// failed to reach: three attempts over a pool over on every worker
/// take its three workers, one each, and each pick says the lifted veto.
#[test]
fn a_retry_leaves_the_workers_the_host_failed_to_reach() {
    let pool = [over(0, 3), over(1, 1), over(2, 2)];
    let mut read = Vec::new();
    for preset in [
        "round_robin",
        "least_load",
        "random",
        "power_of_two",
        "cache_aware",
        "consistent_hashing",
        "passthrough",
    ] {
        let engine = engine_of(preset, false);
        let mut failed: Vec<WorkerId> = Vec::new();
        let mut firsts = Vec::new();
        for attempt in 0..3u64 {
            let cx = Constraints {
                excluded: &failed,
                ..Constraints::default()
            };
            let retry = RequestFacts {
                tried: &failed,
                ..facts(1 + attempt)
            };
            let decision = engine.decide(
                &retry,
                &PoolFacts::default(),
                &pool,
                &cx,
                &mut Scratch::new(),
            );
            let first = order(&decision)[0];
            assert_eq!(
                decision.trace().lifted,
                LiftedVeto::Overload,
                "{preset} attempt {attempt}"
            );
            firsts.push(first);
            failed.push(WorkerId(100 + u64::from(first)));
        }
        read.push((preset, firsts));
    }
    // Each attempt takes a worker no earlier attempt failed to reach.
    for (_, firsts) in &mut read {
        firsts.sort_unstable();
    }
    assert!(
        read.iter().all(|(_, firsts)| firsts == &[0, 1, 2]),
        "{read:?}"
    );
}

/// A steered pick says the veto the rule lifted, the mark a host counts
/// such picks from. A pick the profile's own stages made says
/// none, and so does the shed of a binding that sheds.
#[test]
fn a_steered_pick_says_the_veto_it_lifted() {
    let engine = by_load(false);
    let steered = decide(&engine, &facts(1), &[over(0, 3), over(1, 1)]);
    assert_eq!(steered.trace().lifted, LiftedVeto::Overload);
    let mut under = over(1, 1);
    under.health.overloaded = false;
    let kept = decide(&engine, &facts(1), &[over(0, 3), under]);
    assert_eq!(kept.trace().lifted, LiftedVeto::None);
    let shedding = by_load(true);
    let shed = decide(&shedding, &facts(1), &[over(0, 3), over(1, 1)]);
    assert_eq!(shed.trace().lifted, LiftedVeto::None);
}

/// A binding the engine does not hold cannot be told to shed: the index
/// is the validator's own, and a debug build refuses any other.
#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "is not built"))]
fn a_binding_the_engine_does_not_hold_is_refused_in_a_debug_build() {
    let mut engine = by_load(false);
    engine.shed_when_all_vetoed(7);
}

/// A host's lift puts the decision outside the veto: the filter keeps
/// every row and the profile's own stages pick.
#[test]
fn a_hosts_lift_keeps_the_profiles_own_pick() {
    let engine = engine_of("passthrough", false);
    let pool = [over(0, 3), over(1, 1), over(2, 2)];
    let lifted = Constraints {
        overload_lifted: true,
        ..Constraints::default()
    };
    let decision = engine.decide(
        &facts(1),
        &PoolFacts::default(),
        &pool,
        &lifted,
        &mut Scratch::new(),
    );
    assert_eq!(order(&decision)[0], 0, "the first survivor, as listed");
}

/// A pool a picker draws from ends in the same rule. The rows the draw
/// names are refused as every other row is, the whole pass keeps nobody
/// either, and the binding's word answers: the profile's pick, or the
/// shed.
#[test]
fn a_pool_a_picker_draws_from_ends_in_the_same_rule() {
    let rows = u32::try_from(DRAW_FROM).expect("a small count") + 4;
    // The fewest requests in flight stand on the last row.
    let pool: Vec<Candidate> = (0..rows).map(|at| over(at, rows - at)).collect();
    for preset in [
        "random",
        "round_robin",
        "passthrough",
        "power_of_two",
        "least_load",
    ] {
        let steering = engine_of(preset, false);
        let shedding = engine_of(preset, true);
        for seed in 1..=8 {
            let steered = decide(&steering, &facts(seed), &pool);
            let pick = steered.pick().expect("a pick");
            assert_eq!(pick.trace.lifted, LiftedVeto::Overload, "{preset}");
            assert_eq!(pick.trace.survivors.get(), Some(rows), "{preset}");
            assert_eq!(
                shed_of(&decide(&shedding, &facts(seed), &pool)),
                (ShedReason::Saturated, "not-overloaded"),
                "{preset}, seed {seed}"
            );
        }
    }
}

/// A request that names rows ends in the same rule. Under a picker the
/// rows named join, the draw is asked for such a request: the rows it
/// names are refused as every other row is, the whole pass keeps nobody
/// either, and the binding's word answers: the profile's pick, or the
/// shed.
#[test]
fn a_request_that_names_rows_ends_in_the_same_rule() {
    let rows = u32::try_from(DRAW_FROM).expect("a small count") + 4;
    // The fewest requests in flight stand on the last row; the host
    // names two others.
    let pool: Vec<Candidate> = (0..rows).map(|at| over(at, rows - at)).collect();
    static HASHES: [u64; 16] = [0; 16];
    let holders = [
        AffinityHolder {
            row: 3,
            overlap_blocks: 12,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 7,
            overlap_blocks: 8,
            predicted_blocks: 0,
        },
    ];
    let steering = engine_of("cache_aware", false);
    let shedding = engine_of("cache_aware", true);
    for seed in 1..=8 {
        let naming = RequestFacts {
            block_hashes: &HASHES,
            prompt_tokens: 256,
            named: Some(AffinityRows {
                holders: &holders,
                ..AffinityRows::default()
            }),
            ..facts(seed)
        };
        let steered = decide(&steering, &naming, &pool);
        let pick = steered.pick().expect("a pick");
        assert_eq!(pick.trace.lifted, LiftedVeto::Overload, "seed {seed}");
        assert_eq!(pick.trace.survivors.get(), Some(rows), "seed {seed}");
        assert_eq!(
            shed_of(&decide(&shedding, &naming, &pool)),
            (ShedReason::Saturated, "not-overloaded"),
            "seed {seed}"
        );
    }
}

/// The word is the binding's and not the profile's: two bindings that
/// share one profile answer each by its own, over a pool the whole pass
/// decides and over one a picker draws from. The binding that sheds
/// stands first and then second, so the place the validator names for
/// it is read.
#[test]
fn two_bindings_of_one_profile_answer_each_by_its_own_word() {
    let sheds = || {
        Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        })
    };
    let drawn = u32::try_from(DRAW_FROM).expect("a small count") + 4;
    for shedding_first in [true, false] {
        let mut spec = PolicySpec::preset("random").expect("the preset's form");
        let wildcard = spec.bindings.first_mut().expect("the preset's binding");
        let mut named = wildcard.clone();
        named.matcher.model = "named".into();
        if shedding_first {
            named.overload = sheds();
        } else {
            wildcard.overload = sheds();
        }
        spec.bindings.insert(0, named);
        let engine = spec.validate().expect("the document builds");
        let (steers, strict) = if shedding_first {
            ("m", "named")
        } else {
            ("named", "m")
        };
        for rows in [3, drawn] {
            // The fewest requests in flight stand on the last row.
            let pool: Vec<Candidate> = (0..rows).map(|at| over(at, rows - at)).collect();
            let steered = RequestFacts {
                model: steers,
                ..facts(1)
            };
            assert_eq!(
                decide(&engine, &steered, &pool).trace().lifted,
                LiftedVeto::Overload,
                "{rows} rows, the shedding binding first: {shedding_first}"
            );
            let shed = RequestFacts {
                model: strict,
                ..facts(1)
            };
            assert_eq!(
                shed_of(&decide(&engine, &shed, &pool)),
                (ShedReason::Saturated, "not-overloaded"),
                "{rows} rows, the shedding binding first: {shedding_first}"
            );
        }
    }
}

/// A shed the veto had no part in is not filtered a second time: a pool
/// emptied before the veto ran, a decision whose host lifted the veto
/// itself and a pool with no row over its thresholds cost the one pass
/// they cost without the rule. A pool with one row over its thresholds
/// is filtered again, and sheds at the stage behind the veto.
#[test]
fn a_shed_the_veto_had_no_part_in_costs_one_pass() {
    let counted = |veto_first: bool| counted(Box::new(NotOverloaded), veto_first);
    let pool = [over(0, 1), over(1, 2)];
    // Listed ahead of the veto: the veto never ran.
    let (engine, asked) = counted(false);
    assert_eq!(
        shed_of(&decide(&engine, &facts(1), &pool)),
        (ShedReason::NoEndpoints, "refuses")
    );
    assert_eq!(asked.load(Ordering::Relaxed), pool.len());
    // Listed behind it, under a host's lift: the veto was off already.
    let (engine, asked) = counted(true);
    let lifted = Constraints {
        overload_lifted: true,
        ..Constraints::default()
    };
    let decision = engine.decide(
        &facts(1),
        &PoolFacts::default(),
        &pool,
        &lifted,
        &mut Scratch::new(),
    );
    assert_eq!(shed_of(&decision), (ShedReason::NoEndpoints, "refuses"));
    assert_eq!(asked.load(Ordering::Relaxed), pool.len());
    // Listed behind it, with nobody over its thresholds: the veto ran
    // and refused no row.
    let (engine, asked) = counted(true);
    let mut under = pool;
    for worker in &mut under {
        worker.health.overloaded = false;
    }
    assert_eq!(
        shed_of(&decide(&engine, &facts(1), &under)),
        (ShedReason::NoEndpoints, "refuses")
    );
    assert_eq!(asked.load(Ordering::Relaxed), under.len());
    // One row over its thresholds: the veto refused it, so the lifted
    // pass asks the filter behind the veto about both rows.
    let (engine, asked) = counted(true);
    let mut mixed = under;
    mixed[0].health.overloaded = true;
    assert_eq!(
        shed_of(&decide(&engine, &facts(1), &mixed)),
        (ShedReason::NoEndpoints, "refuses")
    );
    assert_eq!(asked.load(Ordering::Relaxed), 1 + mixed.len());
}

/// The by-assignment path (a picker that leaves the placement to its
/// rule, a request with no key) is steered as the plain path is.
#[test]
fn a_request_placed_by_assignment_is_steered_too() {
    let pool = [over(0, 3), over(1, 1), over(2, 2)];
    let decision = decide(&engine_of("manual", false), &facts(1), &pool);
    assert_eq!(order(&decision), vec![1, 2, 0]);
}

/// The keyed path: a key whose pool is over on every worker goes to the
/// fewest in flight and the steer pins nothing, so the key's pin stands
/// for the decision after the pool recovers.
#[test]
fn a_keyed_request_is_steered_and_the_steer_pins_nothing() {
    let engine = engine_of("manual", false);
    let place = |pool: &[Candidate], now: u64| {
        let keyed = RequestFacts {
            session_key: Identity::plain("k1"),
            now_micros: now,
            ..facts(now)
        };
        let decision = decide(&engine, &keyed, pool);
        let pick = *decision.pick().expect("a pick");
        let target = *pick.targets.first().expect("a target");
        let lease = Lease {
            issued_micros: now,
            session: keyed.session(),
            session_verdict: pick.session_verdict,
            ..Lease::default()
        };
        engine.on_dispatched(&lease, &target, Side::Single, 0);
        (target.position, pick.session_verdict)
    };
    let mut pool = [over(0, 1), over(1, 2), over(2, 3)];
    for c in &mut pool {
        c.health.overloaded = false;
    }
    let (home, _) = place(&pool, 1_000);
    for c in &mut pool {
        c.health.overloaded = true;
    }
    pool[home as usize].in_flight = 9;
    let (steered, verdict) = place(&pool, 2_000);
    assert_ne!(steered, home, "the fewest in flight, not the pin");
    assert_eq!(verdict, SessionVerdict::None);
    for c in &mut pool {
        c.health.overloaded = false;
    }
    assert_eq!(place(&pool, 3_000).0, home, "the pin stands");
}

/// The first turn alone can coincide with the least loaded compatible encoder.
#[test]
fn an_encode_item_rotates_only_among_the_encoders_the_plan_admits() {
    let engine = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
        .expect("the presets' form")
        .validate()
        .expect("the presets build");
    let mut pool = [over(0, 0), over(1, 4), over(2, 2)];
    pool[1].ec_compatible = true;
    pool[2].ec_compatible = true;
    let item = RequestFacts {
        phase: Phase::Encode,
        ..facts(1)
    };
    let mut cycle = [1, 2].map(|seed| {
        let decision = decide(&engine, &RequestFacts { seed, ..item }, &pool);
        assert_eq!(decision.trace().lifted, LiftedVeto::Overload);
        order(&decision)
    });
    cycle.sort_unstable();
    assert_eq!(cycle, [vec![1, 2], vec![2, 1]]);
}
