//! The stage registry can declare label support in builds with in-process worker lists.

#![cfg(feature = "in-process")]

use super::super::{
    Binding, Engine, InTheWay, NotAlone, OwnPicker, Picker, Place, Profile, TieBand,
};
use crate::{
    document::spec::{Needs, PolicySpec, SpecError},
    engine::{
        decision::Targets,
        view::{Candidate, Phase, RequestFacts},
    },
    stages::{
        filters::{Healthy, NotOverloaded, NotTried},
        registry::StageRegistry,
        Lifecycle,
    },
};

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

fn holding() -> StageRegistry {
    StageRegistry::builtin().holding_labels()
}

fn checked(document: &PolicySpec) -> Result<Engine, SpecError> {
    document.validate_in(&holding(), &[])
}

fn engine_of(bindings: &str) -> Engine {
    checked(&document(bindings)).expect("the document validates")
}

/// The view fixes each selector's bit regardless of how a binding orders its labels.
/// Worker lists use the distinct nonzero masks in ascending order.
#[test]
fn a_binding_holds_the_bit_of_each_selector_it_lists() {
    let engine = engine_of(
        r#"{"match":{"model":"gold-*"},"labels":["pool=fast","tier=gold"],"profile":"turns"},
           {"match":{"model":"zoned-*"},"labels":["zone"],"profile":"turns"},
           {"match":{"model":"other-*"},"labels":["tier=gold","pool=fast"],"profile":"turns"},
           {"match":{"model":"*"},"profile":"turns"}"#,
    );
    let held = [0, 1, 2, 3, 4].map(|at| engine.labels_at(at));
    assert_eq!(held, [0b101, 0b010, 0b101, 0, 0]);
    assert!(engine.holds_labels());
    assert_eq!(engine.label_masks(), [0b010, 0b101]);
    // One search of the stored masks gives the index even when bindings share a mask.
    let places = [0b010, 0b101].map(|mask| engine.mask_place(mask));
    assert_eq!(places, [0, 1]);
    let twice_below = engine_of(
        r#"{"match":{"model":"a-*"},"labels":["zone"],"profile":"turns"},
           {"match":{"model":"b-*"},"labels":["zone"],"profile":"turns"},
           {"match":{"model":"c-*"},"labels":["pool=fast","tier=gold"],"profile":"turns"},
           {"match":{"model":"*"},"labels":["tier=gold"],"profile":"turns"}"#,
    );
    let masks = twice_below.label_masks();
    assert_eq!(masks, [0b001, 0b010, 0b101]);
    for (at, mask) in masks.into_iter().enumerate() {
        assert_eq!(twice_below.mask_place(mask), at, "mask {mask:#b}");
    }
    let models = ["gold-1", "zoned-1", "other-1", "m"];
    let held = models.map(|model| engine.holds_labels_for(model, Phase::Single));
    assert_eq!(held, [true, true, true, false]);

    let plain = engine_of(r#"{"match":{"model":"*"},"profile":"turns"}"#);
    assert!(!plain.holds_labels());
    assert!(plain.label_masks().is_empty());
    assert!(!plain.holds_labels_for("m", Phase::Single));
}

/// For a model and phase, the first unconditional match makes later labelled bindings unreachable.
#[test]
fn a_models_requests_can_be_held_where_a_binding_they_can_take_lists_a_label() {
    let engine = engine_of(
        r#"{"match":{"model":"sized-*","prompt_tokens":{"min":8}},"profile":"turns"},
           {"match":{"model":"sized-*"},"labels":["zone"],"profile":"turns"},
           {"match":{"model":"plain-*","prompt_tokens":{"min":8}},"profile":"turns"},
           {"match":{"model":"plain-*"},"profile":"turns"},
           {"match":{"model":"*"},"labels":["tier=gold"],"profile":"turns"}"#,
    );
    let models = ["sized-1", "plain-1", "m"];
    let held = models.map(|model| engine.holds_labels_for(model, Phase::Single));
    assert_eq!(held, [true, false, true]);
}

/// The loan must match direct lookup even without labels. It lasts for the guard's lifetime
/// at the same engine and facts addresses and phase. Nested loans restore the outer loan on drop.
#[test]
fn the_labels_road_lends_the_place_of_the_binding_its_lookup_found() {
    let sized = engine_of(
        r#"{"match":{"model":"sized-*","prompt_tokens":{"min":8}},"labels":["zone"],
            "profile":"turns"},
           {"match":{"model":"sized-*"},"profile":"turns"}"#,
    );
    let tabled = engine_of(
        r#"{"match":{"model":"a"},"profile":"turns"},
           {"match":{"model":"b"},"profile":"turns"},
           {"match":{"model":"c"},"profile":"turns"},
           {"match":{"model":"sized-1"},"labels":["zone"],"profile":"turns"}"#,
    );
    let of = |prompt_tokens| RequestFacts {
        model: "sized-1",
        prompt_tokens,
        ..RequestFacts::default()
    };
    for (engine, other, tokens, mask) in [
        (&sized, &tabled, 8, 0b010),
        (&sized, &tabled, 7, 0),
        (&tabled, &sized, 8, 0b010),
    ] {
        let facts = of(tokens);
        let (held, at) = engine.labels_lent(&facts);
        assert_eq!(held, mask, "{tokens} tokens");
        let at = at.expect("a place under a table of bindings");
        let position = engine.binding_position_of(&facts, Phase::Single);
        assert_eq!(position, u32::try_from(at).ok(), "{tokens} tokens");
        let found = engine.resolve_of(&facts, Phase::Single);
        let (found, index, _) = found.expect("a binding takes the request");
        assert_eq!(engine.lent_place(&facts), None, "no word is stated yet");

        let lending = engine.lend_binding(&facts, at);
        assert_eq!(engine.lent_place(&facts), Some(at), "{tokens} tokens");
        let (read, read_index, _) = engine.resolve_lent(&facts).expect("the binding lent");
        assert!(
            std::ptr::eq(found, read) && index == read_index,
            "{tokens} tokens"
        );
        let copy = facts;
        assert_eq!(engine.lent_place(&copy), None, "a copy stands elsewhere");
        assert_eq!(other.lent_place(&facts), None, "another engine");
        let theirs = other.resolve_of(&copy, Phase::Single);
        let (theirs, their_index, _) = theirs.expect("the other document takes the request");
        let (read, read_index, _) = other.resolve_lent(&copy).expect("its own binding");
        assert!(
            std::ptr::eq(theirs, read) && their_index == read_index,
            "{tokens} tokens"
        );

        let inner = engine.lend_binding(&copy, at);
        assert_eq!(engine.lent_place(&facts), None, "the inner word stands");
        assert_eq!(engine.lent_place(&copy), Some(at), "the inner word");
        drop(inner);
        assert_eq!(engine.lent_place(&facts), Some(at), "the outer word again");
        drop(lending);
        assert_eq!(engine.lent_place(&facts), None, "the word ended");

        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _lending = engine.lend_binding(&facts, at);
            std::panic::resume_unwind(Box::new("a decision that unwinds"));
        }));
        assert!(unwound.is_err(), "{tokens} tokens");
        assert_eq!(engine.lent_place(&facts), None, "no word behind an unwind");
    }

    let stray = RequestFacts {
        model: "other-1",
        ..RequestFacts::default()
    };
    // For a table lookup, `Engine::lend_of` lends one past the last binding on a miss.
    let (held, at) = sized.labels_lent(&stray);
    assert_eq!((held, at), (0, Some(2)), "no binding takes it");
    let lending = sized.lend_binding(&stray, 2);
    assert!(sized.resolve_lent(&stray).is_none(), "declined by the word");
    drop(lending);
    assert!(sized.resolve_lent(&stray).is_none(), "by its own lookup");

    let walked = engine_of(r#"{"match":{"model":"*"},"labels":["zone"],"profile":"turns"}"#);
    let (held, at) = walked.labels_lent(&of(8));
    assert!(held == 0b010 && at.is_none(), "a document the engine walks");
}

/// Every plan needs registry support to use labels. Each selector must exactly match a view
/// entry. Pairs apply the same mask to each side.
#[test]
fn a_label_the_view_does_not_list_is_refused_and_every_plan_takes_the_field() {
    let unlisted =
        document(r#"{"match":{"model":"*"},"labels":["tier=gold","tier"],"profile":"turns"}"#);
    let refused = checked(&unlisted).expect_err("the entry is refused");
    let path = "bindings[0].labels[1]";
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

    let listed = document(r#"{"match":{"model":"*"},"labels":["zone"],"profile":"turns"}"#);
    let not_in_build = |refused: Result<Engine, SpecError>| match refused {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("validated as {other:?}"),
    };
    let field = "bindings[0].labels".to_owned();
    assert_eq!(
        not_in_build(listed.validate()),
        (field.clone(), "holding a binding's workers to labels")
    );
    assert!(checked(&listed).is_ok());

    let request = RequestFacts {
        model: "m",
        ..RequestFacts::default()
    };
    let sides = [(r#""pd-pair""#, ""), (r#""epd""#, r#""encode":"turns","#)];
    for (plan, encode) in sides {
        let several = document(&format!(
            r#"{{"match":{{"model":"*"}},"labels":["zone"],"plan":{plan},
                "profile":{{{encode}"prefill":"turns","decode":"turns"}}}}"#
        ));
        let unheld = (field.clone(), "holding a binding's workers to labels");
        assert_eq!(not_in_build(several.validate()), unheld, "{plan}");
        let engine = checked(&several).expect("the plan takes the field");
        let pair = engine.pair_labels_lent(&request, &mut None);
        assert_eq!((engine.labels_at(0), pair), (0b010, 0b010), "{plan}");
        assert!(engine.holds_labels_for("m", Phase::Prefill), "{plan}");
    }
    let single = engine_of(r#"{"match":{"model":"*"},"labels":["zone"],"profile":"turns"}"#);
    assert_eq!(single.pair_labels_lent(&request, &mut None), 0);
}

/// One pick sees the entire list supplied by the caller. For these built-in round-robin bindings
/// constrained only by labels, `labelled_for` gives the mask index to select matching workers.
#[test]
fn the_place_of_a_labelled_binding_is_not_one_picks() {
    let engine = engine_of(
        r#"{"match":{"model":"gold-*"},"labels":["tier=gold"],"profile":"turns"},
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
        place.map(|(_, at, _, _)| at)
    };
    assert_eq!(labelled(&engine, "gold-1"), Some(0));

    let plain = engine.place_for("chat-1", Phase::Single);
    assert!(matches!(plain, Place::Alone(_)), "{plain:?}");
    assert!(engine.alone_for("chat-1", Phase::Single).is_some());
    assert_eq!(labelled(&engine, "chat-1"), None);

    let two = engine_of(
        r#"{"match":{"model":"zoned-*"},"labels":["zone","tier=gold"],"profile":"turns"},
           {"match":{"model":"gold-*"},"labels":["tier=gold"],"profile":"turns"}"#,
    );
    assert_eq!(two.label_masks(), [0b01, 0b11]);
    assert_eq!(labelled(&two, "gold-1"), Some(0));
    assert_eq!(labelled(&two, "zoned-1"), Some(1));
    assert_eq!(labelled(&two, "chat-1"), None);
}

/// These cases ask about eligibility and never call `pick`.
#[derive(Debug)]
struct Named(&'static str);

impl Lifecycle for Named {}

impl Picker for Named {
    fn name(&self) -> &'static str {
        self.0
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[f32],
        _: TieBand,
        _: &mut Targets,
    ) {
    }

    fn picks_alone(&self) -> bool {
        true
    }

    // The default assumes the picker may refuse based on reports, which blocks one pick.
    fn refuses_by_reports(&self) -> bool {
        false
    }
}

/// A host picker must never get a subset just because it uses a built-in name and `picks_alone`.
/// The builder identifies which pickers can use the labelled subset.
#[test]
fn a_labelled_place_is_one_picks_by_the_kind_its_builder_says() {
    let names = ["round-robin", "passthrough", "random", "best", "mine"];
    let profile = |name: &'static str| {
        let mut profile = Profile::of(name.to_owned(), Box::new(Named(name)));
        profile.filters = vec![
            Box::new(Healthy),
            Box::new(NotOverloaded),
            Box::new(NotTried),
        ];
        profile
    };
    let bound = |(at, name): (u16, &str)| Binding::of(format!("{name}-*"), at);
    let bindings = (0..).zip(names).map(bound).collect();
    let profiles = names.map(profile).into();
    let mut engine = Engine::new(profiles, bindings, 1, Needs::default());
    for at in 0..names.len() {
        engine.hold_to_labels(at, 0b1);
    }
    let kinds = |engine: &Engine| {
        names.map(|name| {
            let model = format!("{name}-1");
            let in_the_way = match engine.place_for(&model, Phase::Single) {
                Place::NotAlone { in_the_way, .. } => Some(in_the_way),
                _ => None,
            };
            assert_eq!(in_the_way, Some(InTheWay::Labels), "{name}");
            let place = engine.labelled_for(&model, Phase::Single);
            place.map(|(_, _, by, _)| by)
        })
    };
    assert_eq!(kinds(&engine), [None; 5], "an engine built in code");
    assert!(!engine.picks_labelled());

    engine.made_by_a_catalog();
    let told = [
        Some(OwnPicker::Turns),
        Some(OwnPicker::InOrder),
        Some(OwnPicker::Draws),
        Some(OwnPicker::Draws),
        None,
    ];
    assert_eq!(kinds(&engine), told);
    assert!(engine.picks_labelled());
}

/// In these four cases labels require building the request, even with no key or only bare facts.
/// The stage or sessions rule still takes precedence when reporting what blocks one pick.
#[test]
fn a_labelled_binding_leaves_no_request_with_no_key_to_one_pick() {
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
        document.bindings[0].labels = vec!["tier=gold".to_owned()];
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

    let mut ruled = PolicySpec::preset("round_robin").expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    ruled.view.headers.clone_from(&manual.view.headers);
    ruled.set_rule(0, manual.rule(0).cloned());
    assert_eq!(short(&ruled), (true, Some(InTheWay::Sessions)));

    labelled(&mut ruled);
    let held = short(&ruled);
    assert_eq!(
        held,
        (false, Some(InTheWay::Sessions)),
        "a rule beside labels"
    );
    let engine = checked(&ruled).expect("the document validates");
    let named = engine.not_alone().map(|place| place.in_the_way);
    assert_eq!(named, Some(InTheWay::Sessions));
}
