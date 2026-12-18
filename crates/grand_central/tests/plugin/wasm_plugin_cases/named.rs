//! Policy specs bind plugins registered with `StageRegistry::plugin` by name to filter, score, or
//! pick stages. The `plugins` block declares use and failure behaviour.

use std::sync::Arc;

#[cfg(feature = "in-process")]
use smg_grand_central::{document::AppliedSpec, engine::InProcess};
use smg_grand_central::{
    document::{PolicySpec, SpecError},
    engine::{Decision, Engine, Filter, Scorer, ShedReason},
    plugins::{
        shared::Failure,
        wasm::{Plugin, Runtime},
    },
    stages::{LeastRequests, StageKind, StageRegistry, StageRegistryError},
    tracking::EventSet,
};

use crate::{
    decide, load, loaded, pick_ids, pool, runtime, spec,
    support::wasm_guest::{self as guest, mode},
};

fn catalog(plugins: &[&Arc<Plugin>]) -> StageRegistry {
    let mut stages = StageRegistry::builtin();
    for plugin in plugins {
        stages.plugin(plugin).expect("a free name");
    }
    stages
}

fn document(plugins: Option<&str>, stages: &str) -> PolicySpec {
    let block = plugins.map_or(String::new(), |block| format!(r#""plugins":{block},"#));
    let text =
        format!(r#"{{"apiVersion":"smg.policy/v1",{block}"profiles":{{"p":{{{stages}}}}}}}"#);
    serde_json::from_str(&text).expect("a well-formed document")
}

fn engine(stages: &StageRegistry, plugins: &str, profile: &str) -> Engine {
    let validated = document(Some(plugins), profile).validate_in(stages, &[]);
    validated.expect("the catalog holds the plugin")
}

fn refusal(stages: &StageRegistry, plugins: Option<&str>, profile: &str) -> SpecError {
    let validated = document(plugins, profile).validate_in(stages, &[]);
    validated.expect_err("a document the validator refuses")
}

/// A plugin whose row lists no lifecycle event, so a spec may name it under `filter` alone.
fn quiet(runtime: &Arc<Runtime>, name: &str, mode: u8) -> Arc<Plugin> {
    let mut row = spec(name, guest::record_guest(), mode);
    row.observes = EventSet::NONE;
    loaded(runtime, row)
}

#[test]
fn a_document_names_a_loaded_plugin_as_a_scorer_a_filter_or_a_picker() {
    let runtime = runtime();
    let candidates = pool(4);
    let scores = load(
        &runtime,
        "scores",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let keeps = quiet(&runtime, "keeps", mode::KEEP_EVEN);
    let picks = load(
        &runtime,
        "picks",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let stages = catalog(&[&scores, &keeps, &picks]);
    assert_eq!(
        stages.plugins().collect::<Vec<_>>(),
        ["scores", "keeps", "picks"]
    );

    let scored = engine(
        &stages,
        r#"{"scores":{}}"#,
        r#""score":[{"scores":{"weight":2}}],"pick":"best""#,
    );
    assert_eq!(
        pick_ids(&decide(&scored, &candidates, 1)),
        vec![103, 102, 101, 100],
        "the plugin's scores rank the rows"
    );
    assert_eq!(
        scores.stats().answered,
        2,
        "the constructor and one score: the document's engine asked the plugin"
    );

    let filtered = engine(
        &stages,
        r#"{"keeps":{}}"#,
        r#""filter":["healthy","keeps"],"score":["least-requests"],"pick":"best""#,
    );
    assert_eq!(
        pick_ids(&decide(&filtered, &candidates, 1)),
        vec![102, 100],
        "the plugin's filter keeps the even positions"
    );

    let picked = engine(
        &stages,
        r#"{"picks":{}}"#,
        r#""score":["least-requests"],"pick":"picks""#,
    );
    assert_eq!(
        pick_ids(&decide(&picked, &candidates, 1)),
        vec![103, 102, 101, 100],
        "the plugin's pick leads"
    );
    assert_eq!(picks.stats().answered, 2, "the constructor and one pick");

    let all = engine(
        &stages,
        r#"{"scores":{},"keeps":{},"picks":{}}"#,
        r#""filter":["keeps"],"score":["scores"],"pick":"picks""#,
    );
    assert_eq!(pick_ids(&decide(&all, &candidates, 1)), vec![102, 100]);
}

/// The spec's `failure` decides, whatever the row says; left out, it is `open`.
#[test]
fn a_named_plugin_fails_as_its_document_says() {
    let runtime = runtime();
    let candidates = pool(4);
    // The rows' own `failure` differs: `declines` is `open`, `keeps-none` is `closed`.
    let declines = load(
        &runtime,
        "declines",
        guest::record_guest(),
        mode::DECLINE_PICK,
    );
    let mut row = spec("keeps-none", guest::record_guest(), mode::DECLINE_FILTER);
    row.failure = Failure::Closed;
    row.observes = EventSet::NONE;
    let keeps_none = loaded(&runtime, row);
    let stages = catalog(&[&declines, &keeps_none]);
    let pick = r#""score":["least-requests"],"pick":"declines""#;
    let filter = r#""filter":["keeps-none"],"score":["least-requests"],"pick":"best""#;
    let ranked = vec![103, 102, 101, 100];

    for word in [r#"{"declines":{}}"#, r#"{"declines":{"failure":"open"}}"#] {
        let open = engine(&stages, word, pick);
        assert_eq!(pick_ids(&decide(&open, &candidates, 1)), ranked, "{word}");
    }
    let closed = engine(&stages, r#"{"declines":{"failure":"closed"}}"#, pick);
    match decide(&closed, &candidates, 1) {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::PolicyDeclined);
            assert_eq!(shed.emptied_by, "declines");
        }
        other => panic!("a shed, not {other:?}"),
    }

    let open = engine(&stages, r#"{"keeps-none":{}}"#, filter);
    assert_eq!(pick_ids(&decide(&open, &candidates, 1)), ranked);
    let closed = engine(&stages, r#"{"keeps-none":{"failure":"closed"}}"#, filter);
    match decide(&closed, &candidates, 1) {
        Decision::Shed(shed) => {
            assert_eq!(shed.reason, ShedReason::NoEndpoints);
            assert_eq!(shed.emptied_by, "keeps-none");
        }
        other => panic!("a shed, not {other:?}"),
    }
}

#[test]
fn a_document_is_refused_by_the_path_of_what_it_cannot_name() {
    let runtime = runtime();
    let named = load(
        &runtime,
        "named",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let kept = load(
        &runtime,
        "binding",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let keeps = quiet(&runtime, "keeps", mode::KEEP_EVEN);
    let stages = catalog(&[&named, &kept, &keeps]);
    let scorer = r#""score":["named"],"pick":"best""#;

    for table in [&StageRegistry::builtin(), &stages] {
        let absent = refusal(
            table,
            Some(r#"{"absent":{}}"#),
            r#""score":["absent"],"pick":"best""#,
        );
        assert_eq!(
            absent.to_string(),
            "plugins.absent: no plugin of that name is loaded in this process"
        );
        assert_eq!(absent.field_path(), "plugins.absent");
        assert_eq!(absent.plugin(), Some("absent"));
    }

    let cases: [(Option<&str>, &str, &str, &str); 9] = [
        (
            Some(r#"{"named":{}}"#),
            r#""pick":"best""#,
            "plugins.named",
            "plugins.named: no profile names this plugin",
        ),
        (
            None,
            scorer,
            "profiles.p.score[0].named",
            "profiles.p.score[0].named: \"named\" is a loaded plugin: name it under `plugins` as well",
        ),
        (
            Some(r#"{"named":{}}"#),
            r#""filter":["named"],"score":["named"],"pick":"best""#,
            "profiles.p.score[0]",
            "profiles.p.score[0]: a plugin at two places of one profile is not in this build",
        ),
        (
            Some(r#"{"named":{"failure":"closed"}}"#),
            scorer,
            "plugins.named.failure",
            "plugins.named.failure: a scorer's plugin scores flat when it fails; `closed` holds for a filter or a picker",
        ),
        (
            Some(r#"{"named":{}}"#),
            r#""filter":["named"],"pick":"best""#,
            "plugins.named",
            "plugins.named: the plugin hears lifecycle events, and this spec names it under `filter` alone, where it is told none",
        ),
        (
            Some(r#"{"keeps":{}}"#),
            r#""filter":[{"keeps":{"rows":2}}],"pick":"best""#,
            "profiles.p.filter[0].keeps",
            "profiles.p.filter[0].keeps = {\"rows\":2} is not left out: this filter takes no parameter, write its bare name",
        ),
        (
            Some(r#"{"named":{}}"#),
            r#""pick":{"named":{"rows":2}}"#,
            "profiles.p.pick.named",
            "profiles.p.pick.named = {\"rows\":2} is not left out: this picker takes no parameter, write its bare name",
        ),
        (
            Some(r#"{"named":{}}"#),
            r#""score":[{"named":{"weight":2,"bonus":1}}],"pick":"best""#,
            "profiles.p.score[0].named.bonus",
            "profiles.p.score[0].named.bonus = 1 is not a parameter of a plugin's scorer, which takes its weight alone",
        ),
        (
            Some(r#"{"binding":{}}"#),
            r#""score":["binding"],"pick":"best""#,
            "plugins.binding",
            "plugins.binding: a name the engine refuses requests under: load the plugin under another name",
        ),
    ];
    for (plugins, profile, path, words) in cases {
        let refused = refusal(&stages, plugins, profile);
        assert_eq!(refused.to_string(), words);
        assert_eq!(refused.field_path(), path, "{words}");
    }

    // A spec cannot supply a plugin source. The host must load it first.
    for key in ["path", "address", "source", "sha256"] {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","plugins":{{"named":{{"{key}":"x"}}}},"profiles":{{"p":{{"pick":"best"}}}}}}"#
        );
        let read = serde_json::from_str::<PolicySpec>(&text);
        let said = read.expect_err("an unknown key").to_string();
        assert!(said.contains(&format!("unknown field `{key}`")), "{said}");
    }
}

/// A plugin whose row lists lifecycle events is refused under `filter` alone: a filter's stage is
/// told none. Naming it as a scorer or picker in another profile lifts the refusal.
#[test]
fn a_plugin_that_hears_the_lifecycle_is_refused_under_filter_alone() {
    let runtime = runtime();
    let hears = load(&runtime, "hears", guest::record_guest(), mode::KEEP_EVEN);
    let keeps = quiet(&runtime, "keeps", mode::KEEP_EVEN);
    let stages = catalog(&[&hears, &keeps]);
    let filter =
        |name: &str| format!(r#""filter":["{name}"],"score":["least-requests"],"pick":"best""#);

    let refused = refusal(&stages, Some(r#"{"hears":{}}"#), &filter("hears"));
    assert_eq!(
        refused.to_string(),
        "plugins.hears: the plugin hears lifecycle events, and this spec names it under `filter` alone, where it is told none"
    );
    assert_eq!(refused.field_path(), "plugins.hears");
    assert_eq!(refused.plugin(), Some("hears"));

    let quiet_alone = engine(&stages, r#"{"keeps":{}}"#, &filter("keeps"));
    assert_eq!(pick_ids(&decide(&quiet_alone, &pool(4), 1)), vec![102, 100]);

    let both = r#"{"apiVersion":"smg.policy/v1","plugins":{"hears":{}},
        "profiles":{"filters":{"filter":["hears"],"score":["least-requests"],"pick":"best"},
                    "scores":{"score":["hears"],"pick":"best"}},
        "bindings":[{"match":{"model":"small*"},"profile":"filters"},{"profile":"scores"}]}"#;
    let both: PolicySpec = serde_json::from_str(both).expect("a well-formed document");
    let built = both.validate_in(&stages, &[]);
    built.expect("a scorer's stage is told the events");

    // A host's own filter over a hearing plugin, registered as a stage, is not refused and needs
    // no `plugins` entry.
    let adapter = load(&runtime, "adapter", guest::record_guest(), mode::KEEP_EVEN);
    let mut own = StageRegistry::builtin();
    let make = move || -> Box<dyn Filter> {
        use smg_grand_central::plugins::wasm::WasmFilter;
        Box::new(WasmFilter::new(adapter.bind(), None))
    };
    own.filter("adapter", make).expect("a free name");
    let as_before = document(None, &filter("adapter")).validate_in(&own, &[]);
    let as_before = as_before.expect("a stage of the catalog, named with no block");
    assert_eq!(pick_ids(&decide(&as_before, &pool(4), 1)), vec![102, 100]);
}

/// An empty `plugins` block is the spec without one: equal, same digest, written without the key.
/// A host's adapter held as a stage is still named with no block.
#[test]
fn a_document_with_no_block_is_the_document_it_was() {
    let bare = document(None, r#""score":["least-requests"],"pick":"best""#);
    let empty = document(Some("{}"), r#""score":["least-requests"],"pick":"best""#);
    assert_eq!(bare, empty);
    assert_eq!(
        bare.digest().expect("a digest"),
        empty.digest().expect("a digest")
    );
    let written = serde_json::to_string(&empty).expect("the document serializes");
    assert!(!written.contains("plugins"), "{written}");

    let runtime = runtime();
    let plugin = load(
        &runtime,
        "adapter",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let mut stages = StageRegistry::builtin();
    let make = move || -> Box<dyn Scorer> {
        use smg_grand_central::plugins::wasm::WasmScorer;
        Box::new(WasmScorer::new(
            plugin.bind(),
            Some(Box::new(LeastRequests)),
        ))
    };
    stages.scorer("adapter", make).expect("a free name");
    let as_before = document(None, r#""score":["adapter"],"pick":"best""#);
    let engine = as_before.validate_in(&stages, &[]);
    let engine = engine.expect("a stage of the catalog, named with no block");
    assert_eq!(
        pick_ids(&decide(&engine, &pool(4), 1)),
        vec![103, 102, 101, 100]
    );
}

#[test]
fn a_plugin_and_a_stage_share_one_namespace() {
    let runtime = runtime();
    let healthy = load(
        &runtime,
        "healthy",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let named = load(
        &runtime,
        "named",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let mut stages = StageRegistry::builtin();
    assert_eq!(
        stages.plugin(&healthy).err(),
        Some(StageRegistryError::Held {
            name: "healthy",
            held: StageKind::Filter
        })
    );
    stages.plugin(&named).expect("a free name");
    let held = StageRegistryError::HeldByPlugin { name: "named" };
    assert_eq!(stages.plugin(&named).err().as_ref(), Some(&held));
    let scorer = stages.scorer("named", || Box::new(LeastRequests));
    assert_eq!(scorer.err().as_ref(), Some(&held));
    let filter = stages.filter_with("named", |_| {
        Err(smg_grand_central::stages::StageError::other("no"))
    });
    assert_eq!(filter.err().as_ref(), Some(&held));
    assert_eq!(
        held.to_string(),
        "stage name \"named\" is already a plugin's"
    );
}

/// A changed `plugins` entry builds anew the profiles that name its plugin, and no other, or a kept
/// stage would fail as the old entry said. Writing the same block again keeps every profile.
#[cfg(feature = "in-process")]
#[test]
fn a_changed_entry_builds_anew_the_profiles_that_name_its_plugin() {
    let runtime = runtime();
    let declines = load(
        &runtime,
        "declines",
        guest::record_guest(),
        mode::DECLINE_PICK,
    );
    let scores = load(
        &runtime,
        "scores",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let stages = catalog(&[&declines, &scores]);
    // Model `m` misses `small*`, so `p` decides the requests.
    let applied = |generation: u64, word: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
            "plugins":{{"declines":{word},"scores":{{}}}},
            "profiles":{{"p":{{"score":["least-requests"],"pick":"declines"}},
                        "q":{{"score":["scores"],"pick":"best"}}}},
            "bindings":[{{"match":{{"model":"small*"}},"profile":"q"}},{{"profile":"p"}}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        spec.expect("the catalog holds the plugins")
    };
    let profile = |spec: &AppliedSpec, name: &str| {
        let profiles = spec.engine().profiles();
        let found = profiles.iter().find(|profile| profile.name == name);
        Arc::clone(found.expect("the profile"))
    };
    let candidates = pool(4);
    let host = InProcess::new(applied(1, "{}"));
    let open = host.spec();
    assert_eq!(
        pick_ids(&decide(open.engine(), &candidates, 1)),
        vec![103, 102, 101, 100]
    );

    let closed = r#"{"failure":"closed"}"#;
    host.apply(applied(2, closed)).expect("a number above");
    let second = host.spec();
    assert!(
        !Arc::ptr_eq(&profile(&second, "p"), &profile(&open, "p")),
        "the profile that names the plugin is built anew"
    );
    assert!(
        Arc::ptr_eq(&profile(&second, "q"), &profile(&open, "q")),
        "the profile that names another plugin is kept"
    );
    let shed = decide(second.engine(), &candidates, 1);
    assert!(matches!(shed, Decision::Shed(_)), "closed: {shed:?}");

    host.apply(applied(3, closed)).expect("a number above");
    let third = host.spec();
    for name in ["p", "q"] {
        assert!(
            Arc::ptr_eq(&profile(&third, name), &profile(&second, name)),
            "{name}: the same block, kept"
        );
    }
}

/// Two profiles that score with `hears`: `kept` picks with the stock picker, `anew` with the plugin
/// `other`, whose entry is `word`. Models matching `small*` go to `anew`, all others to `kept`.
#[cfg(feature = "in-process")]
fn two_that_hear(
    stages: &StageRegistry,
    [kept, anew]: [&str; 2],
    generation: u64,
    word: &str,
) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
        "plugins":{{"hears":{{}},"other":{word}}},
        "profiles":{{"{kept}":{{"score":["hears"],"pick":"best"}},
                    "{anew}":{{"score":["hears"],"pick":"other"}}}},
        "bindings":[{{"match":{{"model":"small*"}},"profile":"{anew}"}},{{"profile":"{kept}"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    let spec = AppliedSpec::validate_in(&document, stages, &[]);
    spec.expect("the catalog holds the plugins")
}

/// An apply that keeps one of two profiles naming `hears` and rebuilds the other tells it a lease
/// event once. Its observer is in the first profile by name; the kept one is `k`, then `z`, against
/// `r`.
#[cfg(feature = "in-process")]
#[test]
fn a_plugin_of_a_kept_profile_and_of_one_built_anew_hears_a_word_once() {
    use smg_grand_central::{
        engine::Target,
        stages::Lifecycle,
        tracking::{Lease, Side},
    };

    let runtime = runtime();
    for (kept, anew) in [("k", "r"), ("z", "r")] {
        let hears = load(
            &runtime,
            "hears",
            guest::record_guest(),
            mode::LEAST_IN_FLIGHT,
        );
        let other = load(&runtime, "other", guest::record_guest(), mode::DECLINE_PICK);
        let stages = catalog(&[&hears, &other]);
        let applied =
            |generation, word: &str| two_that_hear(&stages, [kept, anew], generation, word);
        let profile = |spec: &AppliedSpec, name: &str| {
            let profiles = spec.engine().profiles();
            let found = profiles.iter().find(|profile| profile.name == name);
            Arc::clone(found.expect("the profile"))
        };
        let told = |spec: &AppliedSpec| {
            let before = hears.stats().observed;
            let engine = spec.engine();
            engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
            hears.stats().observed - before
        };

        let host = InProcess::new(applied(1, "{}"));
        let first = host.spec();
        assert_eq!(told(&first), 1, "{kept}: once before the apply");

        host.apply(applied(2, r#"{"failure":"closed"}"#))
            .expect("a number above");
        let second = host.spec();
        assert!(
            Arc::ptr_eq(&profile(&second, kept), &profile(&first, kept)),
            "{kept}: the profile that names the plugin alone is kept"
        );
        assert!(
            !Arc::ptr_eq(&profile(&second, anew), &profile(&first, anew)),
            "{kept}: the profile that names the changed plugin is built anew"
        );
        assert_eq!(told(&second), 1, "{kept}: once after the apply");
    }
}

/// A lease in flight across an apply is told on to the plugin that heard its issue. The plugin
/// hears through its first `score` place in profile-name order, whether that profile is kept or
/// built anew.
#[cfg(feature = "in-process")]
#[test]
fn a_lease_in_flight_is_told_on_to_the_plugin_that_heard_its_issue() {
    use std::time::Instant;

    use smg_grand_central::{
        engine::{LendsLists, LentList, ListCell, Request, RequestMaker, WorkerLists},
        store::GatewayId,
        tracking::DecisionGuard,
    };
    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    struct Asks<'a> {
        request: Request<'a>,
        members: LentList<'a>,
    }

    impl RequestMaker for Asks<'_> {
        fn model(&self) -> &str {
            "m"
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.request
        }
    }

    impl LendsLists for Asks<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.members)
        }
    }

    let runtime = runtime();
    let list: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), "m"))
        .collect();
    for (kept, anew) in [("k", "r"), ("z", "r")] {
        let hears = load(
            &runtime,
            "hears",
            guest::record_guest(),
            mode::LEAST_IN_FLIGHT,
        );
        let other = load(&runtime, "other", guest::record_guest(), mode::DECLINE_PICK);
        let stages = catalog(&[&hears, &other]);
        let applied =
            |generation, word: &str| two_that_hear(&stages, [kept, anew], generation, word);
        let host = InProcess::new(applied(1, "{}"));
        let cell = ListCell::default();
        let asks = Asks {
            request: Request::of(b"request", crate::facts(1)),
            members: LentList::of(&list, &cell),
        };
        let held = DecisionGuard::decide_under(&host, GatewayId::LOCAL, &asks, Instant::now());
        let mut held = held.expect("a decision");
        assert_eq!(hears.stats().observed, 1, "{kept}: the lease's issue");

        host.apply(applied(2, r#"{"failure":"closed"}"#))
            .expect("a number above");
        let issued = hears.stats().observed;
        assert!(held.take(0).is_some(), "{kept}: the first target");
        held.dispatched(Instant::now());
        drop(held);
        assert_eq!(
            hears.stats().observed - issued,
            2,
            "{kept}: the lease's dispatch and its release, after the apply"
        );
    }
}
