//! A gRPC plugin a document names: a catalog takes a loaded plugin
//! (`StageRegistry::plugin`), a policy spec's `plugins` block names it, and
//! a profile runs it as its filter, its scorer or its picker. Its frame
//! asks the one stage of the place the profile names it at, and its stage
//! fails as the document says. Named at two places of one engine, it hears
//! a lease's word once.

use smg_grand_central::{
    document::PolicySpec,
    engine::{Decision, Engine, ShedReason, Target},
    plugins::grpc::Plugin,
    service::proto,
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Side},
};

use crate::{
    decide, lead, load, pool, runtime, spec,
    support::grpc_plugin::{Behaviour, TestPlugin, FILTER, PICK, SCORE},
};

/// The engine of a document of one profile, `p`, that `stages` validates.
fn engine(stages: &StageRegistry, plugins: &str, profile: &str) -> Engine {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","plugins":{plugins},"profiles":{{"p":{{{profile}}}}}}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    let validated = document.validate_in(stages, &[]);
    validated.expect("the catalog holds the plugin")
}

/// A document names a served plugin at each of a profile's three places.
/// The place says which stage the plugin serves: one frame a decision, and
/// the frame asks that stage alone.
#[test]
fn a_document_names_a_served_plugin_and_its_frame_asks_the_stage_of_its_place() {
    let runtime = runtime();
    let mut candidates = pool(4);
    candidates[3].health.healthy = false;
    // The plugin's name, the stage its frame asks, its profile and the
    // lead. The honest plugin scores the least loaded row highest, keeps
    // the healthy rows, and asked for the pick alone it names the row of
    // the lowest combined score, which no stock picker would lead with.
    let places = [
        ("scores", SCORE, r#""score":["scores"],"pick":"best""#, 103),
        (
            "keeps",
            FILTER,
            r#""filter":["keeps"],"score":["least-requests"],"pick":"best""#,
            102,
        ),
        (
            "picks",
            PICK,
            r#""score":["least-requests"],"pick":"picks""#,
            100,
        ),
    ];
    for (name, stage, profile, leads) in places {
        let served = TestPlugin::serve();
        let mut row = spec(&served, name);
        if stage == FILTER {
            // A filter's stage is told no event: its plugin's row lists none.
            row.observes = EventSet::NONE;
        }
        let plugin = Plugin::load(&runtime, row).expect("the plugin loads");
        let mut stages = StageRegistry::builtin();
        stages.plugin(&plugin).expect("a free name");
        assert_eq!(stages.plugins().collect::<Vec<_>>(), [name]);
        let engine = engine(&stages, &format!(r#"{{"{name}":{{}}}}"#), profile);
        let decision = decide(&engine, &candidates, 1);
        assert_eq!(lead(&decision), Some(leads), "{name}: {decision:?}");
        let seen = served.seen();
        assert_eq!(seen.frames.len(), 1, "{name}: one frame for the decision");
        assert_eq!(seen.frames[0].stages, stage, "{name}: its place's stage");
        drop(seen);
        assert_eq!(plugin.stats().answered, 1, "{name}");
    }
}

/// A named plugin's picker fails as the document says: under `closed` a
/// declined pick sheds the request by the plugin's name, and with no word
/// the stock ranking of the combined scores stands.
#[test]
fn a_named_plugins_declined_pick_sheds_under_closed_and_steps_aside_under_open() {
    let runtime = runtime();
    let served = TestPlugin::serve();
    served.behave(Behaviour::Decline {
        stages: PICK,
        reason: proto::decline::Reason::NotApplicable as i32,
    });
    let plugin = load(&runtime, &served, "declines");
    let mut stages = StageRegistry::builtin();
    stages.plugin(&plugin).expect("a free name");
    let pick = r#""score":["least-requests"],"pick":"declines""#;
    let candidates = pool(4);

    let open = engine(&stages, r#"{"declines":{}}"#, pick);
    assert_eq!(lead(&decide(&open, &candidates, 1)), Some(103));

    let closed = engine(&stages, r#"{"declines":{"failure":"closed"}}"#, pick);
    match decide(&closed, &candidates, 2) {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::PolicyDeclined);
            assert_eq!(shed.emptied_by, "declines");
        }
        other => panic!("a shed, not {other:?}"),
    }
    assert_eq!(plugin.stats().declined, 2, "one declined pick a decision");
}

/// A place the plugin's hello leaves out takes the document's `failure`
/// word at every decision, and no frame asks for it. With no word the stock
/// ranking of the combined scores stands. Under `closed` every decision of
/// the profile is shed by the plugin's name. The validator reads no hello:
/// it takes both documents.
#[test]
fn a_place_the_hello_leaves_out_takes_the_failure_word_at_every_decision() {
    let runtime = runtime();
    let served = TestPlugin::serve();
    // The hello claims the scorer's stage alone, and the documents name the
    // plugin as their picker.
    served.script(|s| s.implements = SCORE);
    let plugin = load(&runtime, &served, "scores-alone");
    let mut stages = StageRegistry::builtin();
    stages.plugin(&plugin).expect("a free name");
    let pick = r#""score":["least-requests"],"pick":"scores-alone""#;
    let candidates = pool(4);

    let open = engine(&stages, r#"{"scores-alone":{}}"#, pick);
    for seed in 1..=2 {
        assert_eq!(lead(&decide(&open, &candidates, seed)), Some(103));
    }

    let closed = engine(&stages, r#"{"scores-alone":{"failure":"closed"}}"#, pick);
    for seed in 3..=4 {
        match decide(&closed, &candidates, seed) {
            Decision::Shed(shed) => {
                assert_eq!(shed.reason, ShedReason::PolicyDeclined);
                assert_eq!(shed.emptied_by, "scores-alone");
            }
            other => panic!("a shed, not {other:?}"),
        }
    }
    assert_eq!(served.frames(), 0, "nothing to ask: no frame");
    let stats = plugin.stats();
    assert_eq!(
        (stats.answered, stats.declined),
        (0, 0),
        "no counter moves: {stats:?}"
    );
}

/// A named plugin's decision on a thread whose stream is not open takes the
/// document's `failure` word at once, with no frame and no wait: a named
/// plugin has no fallback stage. With no word the stock ranking of the
/// combined scores stands. Under `closed` the request is shed by the
/// plugin's name, so a host warms each deciding thread (`Plugin::warm`).
#[test]
fn a_named_plugins_cold_thread_takes_the_failure_word_at_once() {
    let runtime = runtime();
    let pick = r#""score":["least-requests"],"pick":"cold""#;
    let candidates = pool(4);
    // Each word has a plugin of its own and one decision, on a thread that
    // has no stream of that plugin. One plugin would not do for both: a
    // later thread can find the stream an ended thread asked for.
    let words = [
        (r#"{"cold":{}}"#, false),
        (r#"{"cold":{"failure":"closed"}}"#, true),
    ];
    for (plugins, sheds) in words {
        let served = TestPlugin::serve();
        let plugin = load(&runtime, &served, "cold");
        let mut stages = StageRegistry::builtin();
        stages.plugin(&plugin).expect("a free name");
        let document = engine(&stages, plugins, pick);
        let decision = std::thread::scope(|scope| {
            let deciding = scope.spawn(|| {
                assert!(!plugin.is_warm(), "this thread has no stream yet");
                decide(&document, &candidates, 1)
            });
            deciding.join().expect("the deciding thread")
        });
        assert_eq!(plugin.stats().cold, 1, "{plugins}: one cold decision");
        assert_eq!(
            served.frames(),
            0,
            "{plugins}: a cold stream takes no frame"
        );
        match decision {
            Decision::Shed(shed) if sheds => {
                assert_eq!(shed.reason, ShedReason::PolicyDeclined);
                assert_eq!(shed.emptied_by, "cold");
            }
            decision if !sheds => assert_eq!(lead(&decision), Some(103)),
            other => panic!("a shed by the plugin's name, not {other:?}"),
        }
    }
}

/// A gRPC plugin whose row lists lifecycle events is refused under `filter`
/// alone, as a WebAssembly one is: a filter's stage is told no event.
#[test]
fn a_named_plugin_that_hears_the_lifecycle_is_refused_under_filter_alone() {
    let runtime = runtime();
    let served = TestPlugin::serve();
    let plugin = load(&runtime, &served, "hears");
    let mut stages = StageRegistry::builtin();
    stages.plugin(&plugin).expect("a free name");
    let text = r#"{"apiVersion":"smg.policy/v1","plugins":{"hears":{}},"profiles":{"p":{"filter":["hears"],"pick":"best"}}}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let refused = document.validate_in(&stages, &[]);
    let refused = refused.expect_err("a filter's stage is told no event");
    assert_eq!(
        refused.to_string(),
        "plugins.hears: the plugin hears lifecycle events, and this spec names it under `filter` alone, where it is told none"
    );
}

/// A document that names the plugin at two places takes both bound sets
/// from one binder: the engine hands a lease's word to the stages of each
/// profile that take it, and the plugin hears it once. An engine that a
/// later validation built over the same catalog has an observer of its own
/// beside the first.
#[test]
fn a_named_plugin_of_two_profiles_hears_a_word_once_an_engine() {
    let runtime = runtime();
    let served = TestPlugin::serve();
    let plugin = load(&runtime, &served, "hears");
    let mut stages = StageRegistry::builtin();
    stages.plugin(&plugin).expect("a free name");
    let text = r#"{"apiVersion":"smg.policy/v1","plugins":{"hears":{}},
        "profiles":{"a":{"score":["least-requests"],"pick":"hears"},
                    "b":{"score":["least-requests"],"pick":"hears"}},
        "bindings":[{"match":{"model":"small*"},"profile":"a"},{"profile":"b"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let built = || {
        let validated = document.validate_in(&stages, &[]);
        validated.expect("the catalog holds the plugin")
    };
    // One word of a lease, told to an engine: how many words the plugin
    // has heard so far.
    let told = |engine: &Engine| {
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
        plugin.stats().observed
    };
    let first = built();
    assert_eq!(told(&first), 1, "two places of one build, one observer");
    let later = built();
    assert_eq!(
        told(&later),
        2,
        "the later engine forwards beside the first"
    );
    assert_eq!(told(&first), 3, "and the first still does");
}
