//! A spec's `plugins` block names loaded plugins registered with `StageRegistry::plugin`.
//! Validation uses the stages advertised at load for the plugin's lifetime.
//!
//! Named plugins have no fallback stage. If the picker declines, its stream omits the pick
//! stage or its thread is cold, `open` (the default) keeps the stock ranking by combined
//! score. Under `closed` the request is shed in the plugin's name.

use smg_grand_central::{
    document::{PolicySpec, SpecError},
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

fn checked(stages: &StageRegistry, plugins: &str, profile: &str) -> Result<Engine, SpecError> {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","plugins":{plugins},"profiles":{{"p":{{{profile}}}}}}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    document.validate_in(stages, &[])
}

fn engine(stages: &StageRegistry, plugins: &str, profile: &str) -> Engine {
    checked(stages, plugins, profile).expect("the catalog holds the plugin")
}

#[test]
fn a_document_names_a_served_plugin_and_its_frame_asks_the_stage_of_its_place() {
    let runtime = runtime();
    let mut candidates = pool(4);
    candidates[3].health.healthy = false;
    // The fixture favours the least loaded row as scorer and keeps healthy rows as filter.
    // Asked only to pick, it leads with the lowest combined score, unlike the stock picker.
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

/// A stage missing at load would force every decision there to use the failure policy.
#[test]
fn a_place_the_load_heard_left_out_is_refused_at_the_check() {
    let runtime = runtime();
    let pick = r#""score":["least-requests"],"pick":"lacks""#;
    let keep = r#""filter":["lacks"],"score":["least-requests"],"pick":"best""#;
    let score = r#""score":["lacks"],"pick":"best""#;
    let rows = [
        (SCORE, r#"{"lacks":{}}"#, pick, "picker", "pick"),
        (
            SCORE,
            r#"{"lacks":{"failure":"closed"}}"#,
            pick,
            "picker",
            "pick",
        ),
        (SCORE, r#"{"lacks":{}}"#, keep, "filter", "filter"),
        (PICK, r#"{"lacks":{}}"#, score, "scorer", "score"),
    ];
    for (implements, plugins, profile, kind, place) in rows {
        let served = TestPlugin::serve();
        served.script(|s| s.implements = implements);
        let mut row = spec(&served, "lacks");
        row.observes = EventSet::NONE;
        let plugin = Plugin::load(&runtime, row).expect("the plugin loads");
        let mut stages = StageRegistry::builtin();
        stages.plugin(&plugin).expect("a free name");
        let refused = checked(&stages, plugins, profile);
        let refused = refused.expect_err("a place the plugin does not serve");
        assert_eq!(
            refused.to_string(),
            format!(
                "plugins.lacks: the plugin said when it was loaded that it serves no {kind}, and this spec names it under `{place}`"
            )
        );
        assert_eq!(
            served.frames(),
            0,
            "{plugins}: a refused document asks nothing"
        );
        if implements == SCORE {
            let listed = engine(&stages, r#"{"lacks":{}}"#, score);
            assert_eq!(lead(&decide(&listed, &pool(4), 1)), Some(103));
            assert_eq!(served.frames(), 1, "the stage the hello listed is asked");
        }
    }
    // Even a lifecycle-only plugin must serve the scorer stage to be named under `score`.
    let served = TestPlugin::serve();
    served.script(|s| s.implements = 0);
    let plugin = load(&runtime, &served, "hears-alone");
    let mut stages = StageRegistry::builtin();
    stages.plugin(&plugin).expect("a free name");
    let hears = r#""score":["hears-alone"],"pick":"best""#;
    let refused = checked(&stages, r#"{"hears-alone":{}}"#, hears);
    let refused = refused.expect_err("a plugin that lists no stage");
    assert_eq!(
        refused.to_string(),
        "plugins.hears-alone: the plugin said when it was loaded that it serves no scorer, and this spec names it under `score`"
    );
}

/// If a later stream omits a bound stage, its thread applies `failure` without asking for it.
#[test]
fn a_later_stream_that_lists_fewer_stages_takes_the_failure_word() {
    let runtime = runtime();
    let served = TestPlugin::serve();
    let plugin = load(&runtime, &served, "narrows");
    let mut stages = StageRegistry::builtin();
    stages.plugin(&plugin).expect("a free name");
    let pick = r#""score":["least-requests"],"pick":"narrows""#;
    let open = engine(&stages, r#"{"narrows":{}}"#, pick);
    let closed = engine(&stages, r#"{"narrows":{"failure":"closed"}}"#, pick);
    let candidates = pool(4);
    served.script(|s| s.implements = SCORE);
    std::thread::scope(|scope| {
        let deciding = scope.spawn(|| {
            plugin.warm().expect("this thread's stream opens");
            for seed in 1..=2 {
                assert_eq!(lead(&decide(&open, &candidates, seed)), Some(103));
            }
            for seed in 3..=4 {
                match decide(&closed, &candidates, seed) {
                    Decision::Shed(shed) => {
                        assert_eq!(shed.reason, ShedReason::PolicyDeclined);
                        assert_eq!(shed.emptied_by, "narrows");
                    }
                    other => panic!("a shed, not {other:?}"),
                }
            }
        });
        deciding.join().expect("the deciding thread");
    });
    assert_eq!(served.frames(), 0, "nothing to ask: no frame");
    let stats = plugin.stats();
    assert_eq!(
        (stats.answered, stats.declined),
        (0, 0),
        "no counter moves: {stats:?}"
    );
}

/// Call `Plugin::warm` on each deciding thread. A cold decision waits for no connection.
#[test]
fn a_named_plugins_cold_thread_takes_the_failure_word_at_once() {
    let runtime = runtime();
    let pick = r#""score":["least-requests"],"pick":"cold""#;
    let candidates = pool(4);
    // Use separate plugins. A new thread can reuse a stream requested by an exited thread.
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

/// As with WebAssembly, the filter stage receives no lifecycle events.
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

/// Revalidating against the same registry must give the new engine its own observer.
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
