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
fn profile_labels_and_labels_of_include_override_effective_labels() {
    let mut doc = PolicySpec::preset("round_robin").expect("preset");
    let first = doc.profiles.remove("round_robin").expect("profile");
    doc.profiles.insert("first".to_owned(), first);
    let random = PolicySpec::preset("random")
        .expect("random preset")
        .profiles
        .remove("random")
        .expect("random profile");
    doc.profiles.insert("random:m".to_owned(), random);
    doc.bindings[0].profile = Some("first".into());
    doc.bindings[0].profile_override = Override::Allowed;

    let catalog = crate::stages::StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");
    let offered = InProcess::labels_of(&spec);
    assert!(
        offered.contains(&"random"),
        "InProcess::labels_of missed override effective label 'random': {offered:?}"
    );
    let engine = InProcess::new(spec);
    let active = engine.spec().profile_labels();
    assert!(
        active.contains(&"random"),
        "SpecHandle::profile_labels missed override effective label 'random': {active:?}"
    );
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

/// Reading `InProcess::labels_of` ahead of applying a spec respects the custom profile cap,
/// agrees with `SpecHandle::profile_labels`, and leaves the single collapse warning to apply.
#[test]
fn labels_of_respects_profile_cap_and_matches_applied_profile_labels() {
    use crate::{
        engine::framework::admission::edges::tests::logged, stages::registry::StageRegistry,
    };

    let catalog = StageRegistry::builtin().naming_profiles();
    let mut doc = PolicySpec::preset("round_robin").expect("preset");
    let template = doc.profiles.remove("round_robin").expect("profile");
    for i in 0..5 {
        doc.profiles.insert(format!("custom_{i}"), template.clone());
    }
    doc.generation = 9;
    doc.bindings[0].profile = Some("custom_0".into());
    doc.bindings[0].profile_override = Override::Allowed;
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid spec");

    let mut offered = Vec::new();
    let mut applied = Vec::new();
    let mut pre_logs = String::new();
    let mut apply_logs = String::new();
    let ((), interned) = with_profile_cap(2, || {
        pre_logs = logged(|| {
            offered = InProcess::labels_of(&spec).into_vec();
        });
        apply_logs = logged(|| {
            let engine = InProcess::new(spec);
            applied = engine.spec().profile_labels();
        });
    });
    assert_eq!(interned, 2);
    assert_eq!(offered, vec!["custom_0", "custom_1", PROFILE_OTHER]);
    assert_eq!(applied, offered);
    assert_eq!(
        pre_logs
            .lines()
            .filter(|line| line.contains("WARN"))
            .count(),
        0,
        "InProcess::labels_of must not emit collapse warnings:\n{pre_logs}"
    );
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
