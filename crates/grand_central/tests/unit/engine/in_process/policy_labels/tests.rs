use super::*;
use crate::document::spec::{BindingSpec, Match, Pairing, ProfileNames};

const OWN: &str = "round_robin";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Build {
    #[default]
    Labelled,
    Refused,
    /// Same spec content as at startup, with the requested generation.
    Unchanged,
    /// One generation behind the request so the engine refuses the apply.
    Stale,
    /// Change both settings the host reads in one load.
    Worded,
}

#[derive(Default)]
struct Noted {
    build: Mutex<Build>,
    calls: Mutex<Vec<String>>,
    /// The number of the document the host's lent state stands under.
    under: Mutex<Option<u64>>,
}

impl Noted {
    fn next(&self, build: Build) {
        *self.build.lock() = build;
    }

    /// The calls noted since the last read.
    fn told(&self) -> Vec<String> {
        std::mem::take(&mut *self.calls.lock())
    }
}

/// Each labelled model gets a copy of `round_robin` even when its label names another policy.
fn document(labels: &BTreeMap<String, String>, generation: u64) -> PolicySpec {
    let mut document = PolicySpec::preset(OWN).expect("a built-in preset");
    document.generation = generation;
    for (model, preset) in labels {
        let name = RoutingSettings::label_profile(preset, model);
        let profile = document.profiles[OWN].clone();
        document.profiles.insert(name.clone(), profile);
        let binding = BindingSpec {
            matcher: Match {
                model: model.clone(),
                ..Match::default()
            },
            profile: Some(ProfileNames::One(name)),
            ..BindingSpec::default()
        };
        document.bindings.insert(0, binding);
    }
    document
}

impl PolicyLabelHost for Noted {
    fn respec(
        &self,
        labels: &BTreeMap<String, String>,
        generation: u64,
        added: Option<(&str, &str)>,
    ) -> Option<(PolicySpec, AppliedSpec)> {
        let models: Vec<&str> = labels.keys().map(String::as_str).collect();
        let call = format!("respec {generation} {models:?} added {added:?}");
        self.calls.lock().push(call);
        let document = match *self.build.lock() {
            Build::Refused => return None,
            Build::Labelled => document(labels, generation),
            Build::Unchanged => document(&BTreeMap::new(), generation),
            Build::Stale => document(labels, generation - 1),
            Build::Worded => {
                let mut document = document(labels, generation);
                document.plans.pd_pair.pairing = Pairing::Strict;
                document.explain.sample = 1;
                document
            }
        };
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        Some((document, spec))
    }

    fn before_apply(&self, document: PolicySpec, _: &AppliedSpec) -> Option<PolicySpec> {
        let number = document.generation;
        self.calls.lock().push(format!("before {number}"));
        let stood = self.under.lock().replace(number)?;
        Some(self::document(&BTreeMap::new(), stood))
    }

    fn applied(&self, generation: u64, labels: usize) {
        let call = format!("applied {generation} of {labels}");
        self.calls.lock().push(call);
    }

    fn stale(&self, followed: Option<PolicySpec>, refusal: &dyn fmt::Display) {
        let followed = followed.map(|document| document.generation);
        *self.under.lock() = followed;
        let call = format!("stale back under {followed:?}: {refusal}");
        self.calls.lock().push(call);
    }
}

fn started() -> (InProcess, PolicyLabels<Noted>) {
    let document = document(&BTreeMap::new(), 1);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    (InProcess::new(spec), PolicyLabels::new(Noted::default()))
}

fn generation(engine: &InProcess) -> u64 {
    engine.spec().generation()
}

#[test]
fn the_first_registration_decides_and_the_last_worker_takes_the_label_away() {
    let (engine, labels) = started();
    assert!(labels.registered(&engine, "m-a", Some("random")));
    let own = RoutingSettings::label_profile("random", "m-a");
    assert_eq!(engine.placing_profile("m-a"), Some(own));
    assert_eq!(engine.placing_profile("m-b").as_deref(), Some(OWN));
    assert_eq!(generation(&engine), 2);
    let told = labels.host().told();
    let first = r#"respec 2 ["m-a"] added Some(("m-a", "random"))"#;
    assert_eq!(told, [first, "before 2", "applied 2 of 1"]);

    assert!(!labels.registered(&engine, "m-a", Some("least_load")));
    assert_eq!(labels.host().told(), [""; 0]);

    assert!(labels.unserved(&engine, "m-a"));
    assert_eq!(engine.placing_profile("m-a").as_deref(), Some(OWN));
    let told = labels.host().told();
    assert_eq!(
        told,
        ["respec 3 [] added None", "before 3", "applied 3 of 0"]
    );
    assert!(labels.registered(&engine, "m-a", Some("power_of_two")));
    assert_eq!(generation(&engine), 4);
}

/// Preset names match after lowercasing with all underscores present or all omitted.
#[test]
fn a_registration_that_names_no_policy_decides_and_builds_nothing() {
    let (engine, labels) = started();
    assert!(!labels.registered(&engine, "m-a", None));
    assert!(!labels.registered(&engine, "m-b", Some("no_such_policy")));
    assert!(!labels.registered(&engine, "m-a", Some("random")));
    assert!(!labels.registered(&engine, "m-b", Some("random")));
    assert_eq!(labels.host().told(), [""; 0]);
    assert!(!labels.unserved(&engine, "m-a"));
    assert_eq!(generation(&engine), 1);

    for (model, spelled, preset) in [
        ("m-c", "PowerOfTwo", "power_of_two"),
        ("m-d", "least_LOAD", "least_load"),
    ] {
        assert!(
            labels.registered(&engine, model, Some(spelled)),
            "{spelled}"
        );
        let own = RoutingSettings::label_profile(preset, model);
        assert_eq!(engine.placing_profile(model), Some(own), "{spelled}");
    }
}

/// The refused label stays out of later builds while the model remains decided.
#[test]
fn a_refused_label_fails_alone_and_stays_decided() {
    let (engine, labels) = started();
    labels.host().next(Build::Refused);
    assert!(!labels.registered(&engine, "m-a", Some("random")));
    assert_eq!(generation(&engine), 1);
    let refused = r#"respec 2 ["m-a"] added Some(("m-a", "random"))"#;
    assert_eq!(labels.host().told(), [refused]);

    labels.host().next(Build::Labelled);
    assert!(!labels.registered(&engine, "m-a", Some("random")));
    assert!(labels.registered(&engine, "m-b", Some("random")));
    let beside = r#"respec 2 ["m-b"] added Some(("m-b", "random"))"#;
    assert_eq!(labels.host().told(), [beside, "before 2", "applied 2 of 1"]);
    assert!(!labels.unserved(&engine, "m-a"));
    assert_eq!(labels.host().told(), [""; 0]);
    assert_eq!(generation(&engine), 2);
}

/// An unchanged spec skips apply but the label still counts in the next build.
#[test]
fn a_spec_that_says_what_stands_is_not_put_in_force() {
    let (engine, labels) = started();
    labels.host().next(Build::Unchanged);
    assert!(!labels.registered(&engine, "m-a", Some(OWN)));
    assert_eq!(generation(&engine), 1);
    let unchanged = r#"respec 2 ["m-a"] added Some(("m-a", "round_robin"))"#;
    assert_eq!(labels.host().told(), [unchanged]);

    labels.host().next(Build::Labelled);
    assert!(labels.registered(&engine, "m-b", Some("random")));
    let both = r#"respec 2 ["m-a", "m-b"] added Some(("m-b", "random"))"#;
    assert_eq!(labels.host().told(), [both, "before 2", "applied 2 of 2"]);
}

/// If the engine refuses an apply, `stale` gets the refusal and the exact return of `before_apply`.
#[test]
fn a_refused_apply_hands_the_host_back_what_it_followed() {
    let (engine, labels) = started();
    assert!(labels.registered(&engine, "m-a", Some("random")));
    assert_eq!(labels.host().told().len(), 3);

    labels.host().next(Build::Stale);
    assert!(!labels.registered(&engine, "m-b", Some("random")));
    assert_eq!(generation(&engine), 2);
    let stale = "stale back under Some(2): generation 2 is not above the standing generation 2";
    let asked = r#"respec 3 ["m-a", "m-b"] added Some(("m-b", "random"))"#;
    assert_eq!(labels.host().told(), [asked, "before 2", stale]);
    assert_eq!(*labels.host().under.lock(), Some(2));

    labels.host().next(Build::Labelled);
    assert!(!labels.unserved(&engine, "m-b"));
    assert_eq!(labels.host().told(), [""; 0]);
}

/// For single requests under settings, match the standing preset or fall back to the settings' own.
#[test]
fn a_label_names_what_places_its_model() {
    let (engine, labels) = started();
    assert!(labels.registered(&engine, "m-a", Some("random")));
    let places = |model, hint, supplied| labels.places(&engine, model, hint, OWN, supplied);
    assert!(places("m-a", "random", false));
    assert!(!places("m-a", OWN, false));
    assert!(places("m-b", OWN, false));
    assert!(places("m-b", "RoundRobin", false));
    assert!(!places("m-b", "random", false));
    assert!(!places("m-a", "no_such_policy", false));

    // A supplied spec compares just the profile name, which includes the model for m-a.
    assert!(!places("m-a", "random", true));
    assert!(places("m-b", OWN, true));
    assert!(!places("m-b", "random", true));
}

/// Applying the spec with or without the label updates both settings through the engine.
#[test]
fn a_change_of_labels_turns_the_two_words_a_host_reads_by_one_load() {
    let (engine, labels) = started();
    let said = || (engine.pairing(), engine.keeps_sample());
    assert_eq!(said(), (Pairing::Lenient, false), "the preset's own");

    labels.host().next(Build::Worded);
    assert!(labels.registered(&engine, "m-a", Some("random")));
    assert_eq!(said(), (Pairing::Strict, true), "the labels' document");

    labels.host().next(Build::Labelled);
    assert!(labels.unserved(&engine, "m-a"));
    assert_eq!(said(), (Pairing::Lenient, false), "without the label");
}
