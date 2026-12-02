//! The cases of a binding that holds its workers to labels: the mask its
//! entries make, what the validator refuses, and what one pick is answered
//! of the binding's place. A catalog says that its host holds such a
//! binding in a build with the engine over worker lists, so the cases are
//! that build's.

#![cfg(feature = "in-process")]

use super::super::{Engine, InTheWay, NotAlone, Place};
use crate::{
    document::spec::{PolicySpec, SpecError},
    engine::view::Phase,
    stages::registry::StageRegistry,
};

/// A document whose view lists the selectors `tier=gold`, `zone` and
/// `pool=fast`, in that order, with the one profile `turns` under
/// `bindings`: a profile one pick decides.
fn document(bindings: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1",
            "view":{{"labels":["tier=gold","zone","pool=fast"]}},
            "profiles":{{"turns":{{
              "filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}}}},
            "bindings":[{bindings}]}}"#
    );
    serde_json::from_str(&text).expect("a well-formed document")
}

/// The stock catalog of a host that holds a binding's labels.
fn holding() -> StageRegistry {
    StageRegistry::builtin().holding_labels()
}

fn checked(document: &PolicySpec) -> Result<Engine, SpecError> {
    document.validate_in(&holding(), &[])
}

fn engine_of(bindings: &str) -> Engine {
    checked(&document(bindings)).expect("the document validates")
}

/// A binding holds one mask: the bit of each selector it lists, which is
/// the selector's place in the view's list, whatever order the binding
/// writes them in. A binding that lists none holds no bit. The document's
/// masks are named once each, ascending, for a list to cut its places by,
/// and a document none of whose bindings lists a label names none.
#[test]
fn a_binding_holds_the_bit_of_each_selector_it_lists() {
    let engine = engine_of(
        r#"{"match":{"model":"gold-*","labels":["pool=fast","tier=gold"]},"profile":"turns"},
           {"match":{"model":"zoned-*","labels":["zone"]},"profile":"turns"},
           {"match":{"model":"other-*","labels":["tier=gold","pool=fast"]},"profile":"turns"},
           {"match":{"model":"*"},"profile":"turns"}"#,
    );
    let held = [0, 1, 2, 3, 4].map(|at| engine.labels_at(at));
    assert_eq!(held, [0b101, 0b010, 0b101, 0, 0]);
    assert!(engine.holds_labels());
    assert_eq!(engine.label_masks(), [0b010, 0b101]);
    // A model's requests can be held where the binding that takes them
    // lists a label.
    let models = ["gold-1", "zoned-1", "other-1", "m"];
    let held = models.map(|model| engine.holds_labels_for(model, Phase::Single));
    assert_eq!(held, [true, true, true, false]);

    let plain = engine_of(r#"{"match":{"model":"*"},"profile":"turns"}"#);
    assert!(!plain.holds_labels());
    assert!(plain.label_masks().is_empty());
    assert!(!plain.holds_labels_for("m", Phase::Single));
}

/// Where a fact of the request chooses among a model's bindings, the
/// model's requests can be held where any binding they can take lists a
/// label. The walk goes from the model's first binding to the first that
/// asks nothing: a labelled binding behind that one takes no request of
/// the model.
#[test]
fn a_models_requests_can_be_held_where_a_binding_they_can_take_lists_a_label() {
    let engine = engine_of(
        r#"{"match":{"model":"sized-*","prompt_tokens":{"min":8}},"profile":"turns"},
           {"match":{"model":"sized-*","labels":["zone"]},"profile":"turns"},
           {"match":{"model":"plain-*","prompt_tokens":{"min":8}},"profile":"turns"},
           {"match":{"model":"plain-*"},"profile":"turns"},
           {"match":{"model":"*","labels":["tier=gold"]},"profile":"turns"}"#,
    );
    let models = ["sized-1", "plain-1", "m"];
    let held = models.map(|model| engine.holds_labels_for(model, Phase::Single));
    assert_eq!(held, [true, false, true]);
}

/// An entry is a selector the view lists, to the letter: one the view
/// does not list is refused by the entry's own path, in the words of a
/// header the view does not list. Under a host whose catalog does not say
/// that it holds a binding's labels the field is refused as it was before
/// the engine kept a mask, and under a pair's plan it is refused in words
/// that name the plan: one set of places holds one list.
#[test]
fn a_label_the_view_does_not_list_and_a_pair_plan_are_refused() {
    let unlisted =
        document(r#"{"match":{"model":"*","labels":["tier=gold","tier"]},"profile":"turns"}"#);
    let refused = checked(&unlisted).expect_err("the entry is refused");
    let path = "bindings[0].match.labels[1]";
    assert_eq!(
        refused,
        SpecError::LabelNotListed {
            path: path.to_owned(),
            name: "tier".to_owned()
        }
    );
    let said = format!("{path}: label \"tier\" is not in view.labels");
    assert_eq!(refused.to_string(), said);
    assert_eq!(refused.field_path(), path);

    let listed = document(r#"{"match":{"model":"*","labels":["zone"]},"profile":"turns"}"#);
    let not_in_build = |refused: Result<Engine, SpecError>| match refused {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("validated as {other:?}"),
    };
    let field = "bindings[0].match.labels".to_owned();
    assert_eq!(
        not_in_build(listed.validate()),
        (field.clone(), "the label matcher")
    );
    assert!(checked(&listed).is_ok());

    let pair = document(
        r#"{"match":{"model":"*","labels":["zone"]},"plan":"pd-pair",
            "profiles":{"prefill":"turns","decode":"turns"}}"#,
    );
    let under_a_pair = "the label matcher under a pair plan";
    assert_eq!(not_in_build(checked(&pair)), (field.clone(), under_a_pair));
    assert_eq!(not_in_build(pair.validate()), (field, "the label matcher"));
}

/// One pick is made over every worker its caller hands, and a labelled
/// binding's requests are placed among the workers that carry its labels.
/// So the place of such a binding is not one pick's, and both answers name
/// the labels. A place of the same document whose binding lists none is
/// still one pick's.
///
/// The engine's own short path is answered apart, and its word of the
/// place is `None`, as before. Under the crate's own rotation, a binding
/// that asks nothing but its labels names that path the place of its mask
/// among the document's masks, ascending: the path cuts its list to the
/// workers that carry the labels and picks among them.
#[test]
fn the_place_of_a_labelled_binding_is_not_one_picks() {
    let engine = engine_of(
        r#"{"match":{"model":"gold-*","labels":["tier=gold"]},"profile":"turns"},
           {"match":{"model":"*"},"profile":"turns"}"#,
    );
    let in_the_way = InTheWay::Labels;
    assert_eq!(
        engine.place_for("gold-1", Phase::Single),
        Place::NotAlone {
            profile: "turns",
            in_the_way
        }
    );
    let named = NotAlone {
        model: "gold-*",
        phase: Phase::Single,
        profile: "turns",
        in_the_way,
    };
    assert_eq!(engine.not_alone(), Some(named));
    assert_eq!(in_the_way.to_string(), "the binding's match on labels");
    assert!(engine.alone_for("gold-1", Phase::Single).is_none());
    let labelled = |engine: &Engine, model| {
        let place = engine.labelled_for(model, Phase::Single);
        place.map(|(_, at)| at)
    };
    assert_eq!(labelled(&engine, "gold-1"), Some(0));

    let plain = engine.place_for("chat-1", Phase::Single);
    assert!(matches!(plain, Place::Alone(_)), "{plain:?}");
    assert!(engine.alone_for("chat-1", Phase::Single).is_some());
    assert_eq!(labelled(&engine, "chat-1"), None);

    let two = engine_of(
        r#"{"match":{"model":"zoned-*","labels":["zone","tier=gold"]},"profile":"turns"},
           {"match":{"model":"gold-*","labels":["tier=gold"]},"profile":"turns"}"#,
    );
    assert_eq!(two.label_masks(), [0b01, 0b11]);
    assert_eq!(labelled(&two, "gold-1"), Some(0));
    assert_eq!(labelled(&two, "zoned-1"), Some(1));
    assert_eq!(labelled(&two, "chat-1"), None);
}

/// A request that states no key is one pick's at two places whose profile
/// holds a stage in the way: under a sessions rule of the assignment
/// `random`, and under the plain ring. At a third no pick decides and no
/// request is made for the whole decision: no stage of the profile reads
/// the request. A fourth is a place one pick decides under a sessions rule:
/// the rule places no request without a key. None of the four is answered
/// of a labelled binding: its request is held to the workers that carry the
/// labels as a request made. The caller of picks alone is named the stage
/// or the rule, as it was.
#[test]
fn a_labelled_binding_leaves_no_request_with_no_key_to_one_pick() {
    // Whether a request with no key is one pick's, and what a caller of
    // picks alone is named.
    let short = |document: &PolicySpec| {
        let engine = checked(document).expect("the document validates");
        let named = match engine.place_for("model-a", Phase::Single) {
            Place::NotAlone { in_the_way, .. } => Some(in_the_way),
            _ => None,
        };
        let alone = engine.alone_for("model-a", Phase::Single);
        (alone.is_some(), named)
    };
    let labelled = |document: &mut PolicySpec| {
        document.view.labels = vec!["tier=gold".to_owned()];
        document.bindings[0].matcher.labels = vec!["tier=gold".to_owned()];
    };
    for (preset, stage) in [
        ("manual", InTheWay::Picker("manual")),
        ("consistent_hashing", InTheWay::Scorer("consistent-hash")),
        ("power_of_two", InTheWay::Scorer("least-load")),
    ] {
        let mut document = PolicySpec::preset(preset).expect("a built-in preset");
        assert_eq!(short(&document), (true, Some(stage)), "{preset}");

        labelled(&mut document);
        let held = short(&document);
        assert_eq!(held, (false, Some(stage)), "{preset}: held to its labels");
    }

    // Round robin's place is one pick's, and the stock rule stands beside it.
    let mut ruled = PolicySpec::preset("round_robin").expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    ruled.view.headers.clone_from(&manual.view.headers);
    ruled.bindings[0]
        .sessions
        .clone_from(&manual.bindings[0].sessions);
    assert_eq!(short(&ruled), (true, Some(InTheWay::Sessions)));

    labelled(&mut ruled);
    let held = short(&ruled);
    assert_eq!(
        held,
        (false, Some(InTheWay::Sessions)),
        "a rule beside labels"
    );
    // A caller of picks alone is named the rule too, as it was before the
    // fourth answer stood: no public answer of a labelled binding moves.
    let engine = checked(&ruled).expect("the document validates");
    let named = engine.not_alone().map(|place| place.in_the_way);
    assert_eq!(named, Some(InTheWay::Sessions));
}
