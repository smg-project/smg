use super::*;
use crate::document::spec::{BindingSpec, Match, Pairing, ProfileNames};

const OWN: &str = "round_robin";

/// What a case's host is told to do at its next build.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Build {
    /// The document of the labels, numbered as asked.
    #[default]
    Labelled,
    /// No spec: the maker refuses the labels.
    Refused,
    /// The standing document's text under the number asked: a spec that
    /// says what the standing one says.
    Unchanged,
    /// The document of the labels under the number before the one asked:
    /// the engine refuses its apply.
    Stale,
    /// The document of the labels, pairing strictly and keeping a sample
    /// of its decisions: the two words an engine's host reads by one load.
    Worded,
}

/// A host that makes the `round_robin` preset's document with a profile
/// of its own for each label, and notes every call the table makes it.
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

/// The preset's document with a copy of its profile for each label, named
/// for the label's policy and its model and bound to that model.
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

/// An engine under the preset's own document, numbered 1, and a table
/// over a host that notes its calls.
fn started() -> (InProcess, PolicyLabels<Noted>) {
    let document = document(&BTreeMap::new(), 1);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    (InProcess::new(spec), PolicyLabels::new(Noted::default()))
}

fn generation(engine: &InProcess) -> u64 {
    engine.spec().generation()
}

/// The model's first registration decides its policy by its label: the
/// host makes the spec that names it, is called ahead of the apply and
/// behind it, and a profile of the model's own places its single requests.
/// A later registration's label changes nothing and asks the host nothing.
/// The decision goes with the model's last worker: the spec is built
/// without the label.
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
    // The model is undecided again: its next first registration decides.
    assert!(labels.registered(&engine, "m-a", Some("power_of_two")));
    assert_eq!(generation(&engine), 4);
}

/// A registration with no label decides its model, and so does a label
/// that names no policy: neither asks the host anything, and neither
/// lets a later label of the model in. A label is read in lower case,
/// with or without its preset's underscores.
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

/// A label the host's maker refuses fails alone: the spec in force stays,
/// the model stays decided, and its label is handed with no later build.
/// Another model's label builds beside it, and the refused model's last
/// worker builds nothing.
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

/// A spec that says what the standing one says is not put in force: the
/// host is called for no apply, and the engine keeps its number. The
/// label stands all the same, and is handed with the next build.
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

/// Behind an apply the engine refuses, the host is handed back what it
/// answered ahead of the apply, with the engine's own words. The label
/// does not stand: its model's last worker builds nothing.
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

/// A label names what places its model where it names the policy that
/// stands for the model, or the settings' own for a model none stands
/// for. Beside a supplied spec the placing profile's name alone is read.
/// A name that is no policy's places nothing.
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

    // Beside a supplied spec: the model's own profile is named for the
    // policy and the model, so no policy's name is its name.
    assert!(!places("m-a", "random", true));
    assert!(places("m-b", OWN, true));
    assert!(!places("m-b", "random", true));
}

/// A change of labels puts its spec in force by the engine's own apply, so
/// the two words a host reads of the engine by one load turn there too:
/// the labels' document says them, and the document built without the
/// label says them back.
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
