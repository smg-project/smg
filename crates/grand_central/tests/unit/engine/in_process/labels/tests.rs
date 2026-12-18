use std::ptr;

use super::{super::InProcess, *};
use crate::{
    document::spec::{BindingSpec, Match, Override, PolicySpec},
    engine::{decision::Trace, Phase},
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
    of(spec)[position_of(spec, name)]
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
    let same = ptr::eq(another.loaded().label_at(1), engine.loaded().label_at(1));
    assert!(same, "one string a name");
    let none = (
        engine.loaded().label_at(2),
        engine.loaded().label_at(Trace::NO_PROFILE),
    );
    assert_eq!(none, ("", ""));
}

/// For a nonempty model id, a `preset:model` profile placing that model's single requests
/// uses the preset's own string across models, bypassing `intern`.
#[test]
fn a_labelled_models_profile_bears_its_policy() {
    for preset in PRESETS {
        let own = |model: &str| RoutingSettings::label_profile(preset, model);
        let (first, second) = (own("m-a"), own("m-b"));
        let document = document(&[(&first, "m-a"), (&second, "m-b")]);
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let labels = of(&spec);
        let label = |name: &str| labels[position_of(&spec, name)];
        let (one, other) = (label(&first), label(&second));
        assert_eq!((one, other), (preset, preset));
        assert_eq!(label("round_robin"), "round_robin", "{preset}");
        assert!(ptr::eq(one, other), "{preset}: one label a policy");
        assert!(!ptr::eq(one, intern(preset)), "{preset}: no kept name");
    }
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
