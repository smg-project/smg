use std::ptr;

use super::{super::InProcess, *};
use crate::{
    document::spec::{BindingSpec, Match, Override, PolicySpec},
    engine::{decision::Trace, Phase},
    names::{tests::with_profile_cap, PROFILE_OTHER},
};

/// The last pair in `bound` comes first, ahead of the preset's catch-all.
fn document(bound: &[(&str, &str)]) -> PolicySpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    for (name, model) in bound {
        let profile = document.profiles["round_robin"].clone();
        document.profiles.insert((*name).to_owned(), profile);
        let binding = BindingSpec {
            matcher: Match {
                model: (*model).to_owned(),
                ..Match::default()
            },
            profile: Some((*name).into()),
            ..BindingSpec::default()
        };
        document.bindings.insert(0, binding);
    }
    document
}

fn position_of(spec: &AppliedSpec, name: &str) -> usize {
    let profiles = spec.engine().profiles();
    let at = profiles.iter().position(|profile| profile.name == name);
    at.expect("the document holds the profile")
}

fn label_of(spec: &AppliedSpec, name: &str) -> &'static str {
    of(spec, &mut ProfileCollapses::default())[position_of(spec, name)]
}

/// Engines share each interned name within a process. Missing positions and decisions before
/// profile selection get the empty label.
#[test]
fn a_profiles_label_is_read_by_its_position_in_the_document() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let spare = document.profiles["round_robin"].clone();
    document.profiles.insert("a_spare".to_owned(), spare);
    let engine_of = |document: &PolicySpec| {
        InProcess::new(AppliedSpec::validate(document).expect("the document validates"))
    };
    let (engine, another) = (engine_of(&document), engine_of(&document));
    let labels = (engine.loaded().label_at(0), engine.loaded().label_at(1));
    assert_eq!(labels, ("a_spare", "round_robin"));
    let same = ptr::eq(another.loaded().label_at(0), engine.loaded().label_at(0));
    assert!(same, "one string a name");
    let none = (
        engine.loaded().label_at(2),
        engine.loaded().label_at(Trace::NO_PROFILE),
    );
    assert_eq!(none, ("", ""));
}

/// For a nonempty model id, a `preset:model` profile placing that model's single requests
/// uses the preset's own string across models without taking a slot in the bounded profile table.
#[test]
fn a_labelled_models_profile_bears_its_policy() {
    let ((), interned) = with_profile_cap(16, || {
        for preset in PRESETS {
            let own = |model: &str| RoutingSettings::label_profile(preset, model);
            let (first, second) = (own("m-a"), own("m-b"));
            let document = document(&[(&first, "m-a"), (&second, "m-b")]);
            let spec = AppliedSpec::validate(&document).expect("the document validates");
            let labels = of(&spec, &mut ProfileCollapses::default());
            let label = |name: &str| labels[position_of(&spec, name)];
            let (one, other) = (label(&first), label(&second));
            assert_eq!((one, other), (preset, preset));
            assert_eq!(label("round_robin"), "round_robin", "{preset}");
            assert!(ptr::eq(one, other), "{preset}: one label a policy");
            assert!(
                !ptr::eq(one, crate::names::intern(preset)),
                "{preset}: no kept name"
            );
        }
    });
    assert_eq!(
        interned, 0,
        "preset:model labels must take no slot in the custom profile table"
    );
}

#[test]
fn a_profile_named_for_a_model_it_does_not_place_bears_its_name() {
    let named = RoutingSettings::label_profile("least_load", "m-a");
    let document = document(&[(&named, "another")]);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let placing = spec.engine().profile_for("m-a", Phase::Single);
    let placing = placing.map(|(_, profile)| profile.name.as_str());
    assert_eq!(placing, Some("round_robin"));
    assert_eq!(label_of(&spec, &named), named);
}

#[test]
fn a_name_that_begins_with_no_preset_bears_its_name() {
    let document = document(&[("mine:m-a", "m-a")]);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let placing = spec.engine().profile_for("m-a", Phase::Single);
    let placing = placing.map(|(_, profile)| profile.name.as_str());
    assert_eq!(placing, Some("mine:m-a"));
    assert_eq!(label_of(&spec, "mine:m-a"), "mine:m-a");
}

/// The label belongs to the profile, so it also covers other models matched by the pattern.
#[test]
fn a_pattern_that_places_the_named_model_gives_its_policy_too() {
    let named = RoutingSettings::label_profile("least_load", "m-a");
    let document = document(&[(&named, "m-*")]);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let at = position_of(&spec, &named);
    for model in ["m-a", "m-b"] {
        let placing = spec.engine().profile_for(model, Phase::Single);
        let placing = placing.map(|(placed, _)| usize::from(placed));
        assert_eq!(placing, Some(at), "{model}");
    }
    assert_eq!(label_of(&spec, &named), "least_load");
}

/// Settings never generate a labelled profile for an empty id, even if a binding matches it.
#[test]
fn a_name_that_ends_at_its_colon_bears_its_name() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let profile = document.profiles.remove("round_robin");
    let profile = profile.expect("the preset's profile");
    document.profiles.insert("least_load:".to_owned(), profile);
    document.bindings.clear();
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let placing = spec.engine().profile_for("", Phase::Single);
    let placing = placing.map(|(_, profile)| profile.name.as_str());
    assert_eq!(placing, Some("least_load:"));
    assert_eq!(label_of(&spec, "least_load:"), "least_load:");
}

#[test]
fn apply_before_publish_and_profile_labels_include_override_effective_labels() {
    let mut base = PolicySpec::preset("round_robin").expect("preset");
    base.generation = 1;
    let engine = InProcess::new(AppliedSpec::validate(&base).expect("base spec"));

    let mut doc = PolicySpec::preset("round_robin").expect("preset");
    let first = doc.profiles.remove("round_robin").expect("profile");
    doc.profiles.insert("first".to_owned(), first);
    let random = PolicySpec::preset("random")
        .expect("random preset")
        .profiles
        .remove("random")
        .expect("random profile");
    doc.profiles.insert("random:m".to_owned(), random);
    doc.generation = 2;
    doc.bindings[0].profile = Some("first".into());
    doc.bindings[0].profile_override = Override::Allowed;

    let catalog = crate::stages::StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
    let mut offered = Vec::new();
    let mut seen_gen = 0;
    engine
        .apply_before_publish(spec, |labels| {
            seen_gen = engine.spec().generation();
            offered = labels.to_vec();
        })
        .expect("apply g2");
    assert_eq!(seen_gen, 1, "callback must run before publishing g2");
    assert!(
        offered.contains(&"random"),
        "apply_before_publish missed override effective label 'random': {offered:?}"
    );
    let active = engine.spec().profile_labels();
    assert!(
        active.contains(&"random"),
        "SpecHandle::profile_labels missed override effective label 'random': {active:?}"
    );
    assert_eq!(offered, active);
}

/// Reloading specs with ever-new custom profile names keeps the profile intern table bounded,
/// reuses entries when admitted names return, and leaves presets uncounted.
#[test]
fn reloading_distinct_profile_names_keeps_interned_names_bounded() {
    let spec_named = |name: &str, generation: u64| {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        let profile = doc.profiles.remove("round_robin").expect("profile");
        doc.profiles.insert(name.to_owned(), profile);
        doc.bindings[0].profile = Some(name.into());
        doc.generation = generation;
        AppliedSpec::validate(&doc).expect("valid spec")
    };
    let cap = 16;
    let ((), interned) = with_profile_cap(cap, || {
        let engine = InProcess::new(spec_named("reload_profile_1", 1));
        let first = engine.loaded().label_at(0);
        assert_eq!(first, "reload_profile_1");
        for generation in 2..=65 {
            let name = format!("reload_profile_{generation}");
            engine.apply(spec_named(&name, generation)).expect("apply");
            let expected = if generation <= cap as u64 {
                name.as_str()
            } else {
                PROFILE_OTHER
            };
            assert_eq!(engine.loaded().label_at(0), expected);
        }
        // Returning admitted name reuses its interned allocation even at capacity.
        engine
            .apply(spec_named("reload_profile_1", 66))
            .expect("return admitted name");
        let returned = engine.loaded().label_at(0);
        assert!(ptr::eq(first, returned), "returning name reuses its entry");
        // Built-in presets stay distinct even when the custom table is full.
        engine
            .apply(spec_named("cache_aware", 67))
            .expect("restore preset");
        assert_eq!(engine.loaded().label_at(0), "cache_aware");
    });
    assert_eq!(
        interned, cap,
        "reloading 65 distinct profile names must stay bounded at cap={cap}"
    );
}

/// Loading a spec with an override-enabled binding and multiple collapsing custom profiles
/// emits one aggregated warning for the load instead of repeating warnings per override variant.
#[test]
fn override_variants_emit_one_aggregated_collapse_warning() {
    use crate::{
        engine::framework::admission::edges::tests::logged, stages::registry::StageRegistry,
    };

    let catalog = StageRegistry::builtin().naming_profiles();
    let mut doc = PolicySpec::preset("round_robin").expect("preset");
    let template = doc.profiles.remove("round_robin").expect("profile");
    for i in 0..5 {
        doc.profiles.insert(format!("custom_{i}"), template.clone());
    }
    doc.generation = 7;
    doc.bindings[0].profile = Some("custom_0".into());
    doc.bindings[0].profile_override = Override::Allowed;
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");

    let mut logs = String::new();
    let ((), interned) = with_profile_cap(1, || {
        logs = logged(|| {
            let engine = InProcess::new(spec);
            assert_eq!(engine.loaded().label_at(0), "custom_0");
            assert_eq!(engine.loaded().label_at(1), PROFILE_OTHER);
        });
    });
    assert_eq!(interned, 1);

    let warns = logs.lines().filter(|line| line.contains("WARN")).count();
    assert_eq!(
        warns, 1,
        "expected one aggregated WARN for the spec load, got {warns}:\n{logs}"
    );
    assert!(
        logs.contains("generation=7")
            && logs.contains("collapsed=4")
            && logs.contains("interned=1")
            && logs.contains("cap=1"),
        "expected aggregated collapse summary in log, got: {logs}"
    );
}

/// `InProcess::apply_before_publish` respects the custom profile cap, matches
/// `SpecHandle::profile_labels`, logs one aggregated collapse warning, and skips stale specs
/// without invoking the callback or consuming intern slots.
#[test]
fn apply_before_publish_respects_profile_cap_and_skips_stale_specs() {
    use crate::{
        engine::framework::admission::edges::tests::logged, stages::registry::StageRegistry,
    };

    let catalog = StageRegistry::builtin().naming_profiles();
    let mut base = PolicySpec::preset("round_robin").expect("preset");
    base.generation = 1;
    let engine = InProcess::new(AppliedSpec::validate(&base).expect("base spec"));

    let mut doc = PolicySpec::preset("round_robin").expect("preset");
    let template = doc.profiles.remove("round_robin").expect("profile");
    for i in 0..5 {
        doc.profiles.insert(format!("custom_{i}"), template.clone());
    }
    doc.generation = 9;
    doc.bindings[0].profile = Some("custom_0".into());
    doc.bindings[0].profile_override = Override::Allowed;
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");

    let mut stale_doc = PolicySpec::preset("round_robin").expect("preset");
    let stale_tpl = stale_doc.profiles.remove("round_robin").expect("profile");
    stale_doc
        .profiles
        .insert("stale_only".to_owned(), stale_tpl);
    stale_doc.bindings[0].profile = Some("stale_only".into());
    stale_doc.generation = 1;
    let stale_spec = AppliedSpec::validate(&stale_doc).expect("valid stale spec");

    let mut offered = Vec::new();
    let mut applied = Vec::new();
    let mut apply_logs = String::new();
    let mut stale_called = false;
    let ((), interned) = with_profile_cap(2, || {
        assert!(engine
            .apply_before_publish(stale_spec, |_| {
                stale_called = true;
            })
            .is_err());
        apply_logs = logged(|| {
            engine
                .apply_before_publish(spec, |labels| {
                    offered = labels.to_vec();
                })
                .expect("apply g9");
            applied = engine.spec().profile_labels();
        });
    });
    assert!(!stale_called, "stale spec must not invoke before_publish");
    assert_eq!(interned, 2);
    assert_eq!(offered, vec!["custom_0", "custom_1", PROFILE_OTHER]);
    assert_eq!(applied, offered);
    assert_eq!(
        apply_logs
            .lines()
            .filter(|line| line.contains("WARN"))
            .count(),
        1,
        "expected one aggregated WARN on apply:\n{apply_logs}"
    );
    assert!(
        apply_logs.contains("generation=9")
            && apply_logs.contains("collapsed=3")
            && apply_logs.contains("interned=2")
            && apply_logs.contains("cap=2"),
        "expected aggregated collapse summary in log, got: {apply_logs}"
    );
}

/// An override variant discarded by `take_named` must not intern a custom profile label slot
/// ahead of apply or push the next real custom profile into `other`.
#[test]
fn discarded_override_variant_does_not_consume_profile_label_slot() {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

    use crate::{
        engine::{Candidate, Constraints, Filter, RequestFacts},
        stages::{filters::Healthy, registry::StageRegistry},
    };

    #[derive(Debug)]
    struct Flipping(bool);
    impl Filter for Flipping {
        fn name(&self) -> &'static str {
            "flipping"
        }
        fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
            Healthy.keep(facts, row, cx)
        }
        fn refuses_by_reports(&self) -> bool {
            self.0
        }
        fn row_wise(&self) -> bool {
            Healthy.row_wise()
        }
    }

    let builds = AtomicU8::new(0);
    let mut catalog = StageRegistry::builtin().naming_profiles();
    catalog
        .filter("flipping", move || {
            Box::new(Flipping(builds.fetch_add(1, Relaxed) > 1))
        })
        .expect("free filter name");

    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 2,
        "profiles": {
            "random:m": { "filter": ["flipping"], "pick": "random" },
            "round_robin": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "random:m",
            "override": "allowed"
        }]
    }"#;
    let doc: PolicySpec = serde_json::from_str(text).expect("spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");

    let mut next_doc = PolicySpec::preset("round_robin").expect("preset");
    let template = next_doc.profiles.remove("round_robin").expect("profile");
    next_doc.profiles.insert("real_custom".to_owned(), template);
    next_doc.bindings[0].profile = Some("real_custom".into());
    next_doc.generation = 3;
    let next_spec = AppliedSpec::validate(&next_doc).expect("valid next spec");

    let mut base_doc = PolicySpec::preset("round_robin").expect("preset");
    base_doc.generation = 1;
    let engine = InProcess::new(AppliedSpec::validate(&base_doc).expect("base spec"));

    let ((), interned) = with_profile_cap(1, || {
        let mut offered = Vec::new();
        let mut seen_gen = 0;
        engine
            .apply_before_publish(spec, |labels| {
                seen_gen = engine.spec().generation();
                offered = labels.to_vec();
            })
            .expect("apply g2");
        assert_eq!(seen_gen, 1, "callback must run before publishing g2");
        assert_eq!(
            offered,
            engine.spec().profile_labels(),
            "offered labels must match surviving applied labels"
        );
        assert!(
            !offered.contains(&"random:m"),
            "discarded override label must not appear: {offered:?}"
        );
        engine.apply(next_spec).expect("apply g3");
        assert_eq!(
            engine.loaded().label_at(0),
            "real_custom",
            "next valid custom label collapsed to other"
        );
    });
    assert_eq!(interned, 1, "only real_custom should occupy the one slot");
}
