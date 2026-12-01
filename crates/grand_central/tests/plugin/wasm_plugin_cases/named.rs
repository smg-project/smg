//! A plugin a document names: a catalog takes a loaded plugin
//! (`StageRegistry::plugin`), a policy spec's `plugins` block names it, and
//! a profile runs it as its filter, its scorer or its picker. The
//! document's `failure` word decides what its stage does when it does not
//! answer. What a document cannot do: name a plugin the process does not
//! hold loaded, state a source, name a plugin the block leaves out, or
//! write a word that would hold nothing.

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

/// The stock stages and `plugins`, each under the name it was loaded under.
fn catalog(plugins: &[&Arc<Plugin>]) -> StageRegistry {
    let mut stages = StageRegistry::builtin();
    for plugin in plugins {
        stages.plugin(plugin).expect("a free name");
    }
    stages
}

/// A document of one profile, `p`, with `stages` for its stage lists, and
/// `plugins` for its `plugins` block where it writes one.
fn document(plugins: Option<&str>, stages: &str) -> PolicySpec {
    let block = plugins.map_or(String::new(), |block| format!(r#""plugins":{block},"#));
    let text =
        format!(r#"{{"apiVersion":"smg.policy/v1",{block}"profiles":{{"p":{{{stages}}}}}}}"#);
    serde_json::from_str(&text).expect("a well-formed document")
}

/// The engine of a document that `stages` validates.
fn engine(stages: &StageRegistry, plugins: &str, profile: &str) -> Engine {
    let validated = document(Some(plugins), profile).validate_in(stages, &[]);
    validated.expect("the catalog holds the plugin")
}

/// The refusal of a document that `stages` does not validate.
fn refusal(stages: &StageRegistry, plugins: Option<&str>, profile: &str) -> SpecError {
    let validated = document(plugins, profile).validate_in(stages, &[]);
    validated.expect_err("a document the validator refuses")
}

/// A plugin whose row lists no lifecycle event: one a document may name
/// under `filter` alone.
fn quiet(runtime: &Arc<Runtime>, name: &str, mode: u8) -> Arc<Plugin> {
    let mut row = spec(name, guest::record_guest(), mode);
    row.observes = EventSet::NONE;
    loaded(runtime, row)
}

/// A document names a loaded plugin at each of a profile's three places,
/// and the place says which stage the plugin serves: its scores rank the
/// rows, its filter keeps the rows it keeps, its pick leads.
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

    // The plugin's scores under the stock picker: the least loaded row leads.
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

    // The plugin's filter under a stock scorer: the even positions alone.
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

    // The plugin's pick over a stock scorer's scores: its lead, then the
    // rows the scores rank behind it.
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

    // One document names the three, each at its own place.
    let all = engine(
        &stages,
        r#"{"scores":{},"keeps":{},"picks":{}}"#,
        r#""filter":["keeps"],"score":["scores"],"pick":"picks""#,
    );
    assert_eq!(pick_ids(&decide(&all, &candidates, 1)), vec![102, 100]);
}

/// A named plugin's stage fails as the document says, whatever its row
/// says: under `closed` a picker that declines sheds the request by the
/// plugin's name and a filter that declines empties the pool, and with no
/// word, or under `open`, each steps aside.
#[test]
fn a_named_plugin_fails_as_its_document_says() {
    let runtime = runtime();
    let candidates = pool(4);
    // The rows' own words are the other way round.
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

    // The row says `closed`, and the document says nothing: open.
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

/// What the validator refuses of a document's plugins, each by its path
/// and in its own words: a name no loaded plugin bears, an entry no
/// profile names, a loaded plugin the block leaves out, a plugin at two
/// places of one profile, `closed` on a scorer's plugin, a plugin that
/// hears lifecycle events under `filter` alone, parameters under a
/// plugin's filter or picker, a key beside a scorer's weight, and a plugin
/// loaded under a name the engine refuses requests under.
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

    // No plugin of the name is loaded: over the stock table, and over a
    // host's own that holds another.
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

    // The path and the words of each other refusal.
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

    // An entry is closed: it has no key for a source.
    for key in ["path", "address", "source", "sha256"] {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","plugins":{{"named":{{"{key}":"x"}}}},"profiles":{{"p":{{"pick":"best"}}}}}}"#
        );
        let read = serde_json::from_str::<PolicySpec>(&text);
        let said = read.expect_err("an unknown key").to_string();
        assert!(said.contains(&format!("unknown field `{key}`")), "{said}");
    }
}

/// A plugin whose row lists lifecycle events is told them through a
/// scorer's stage or a picker's, and a filter's stage is told none. A
/// document that names such a plugin under `filter` alone is refused at
/// the plugin's entry. One that names it as another profile's scorer as
/// well validates, and so does one that names a plugin that lists no
/// event. A host's own filter adapter over a hearing plugin, held as a
/// stage, is named as before, with no block.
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

    // A plugin that lists no event stands under `filter` alone.
    let quiet_alone = engine(&stages, r#"{"keeps":{}}"#, &filter("keeps"));
    assert_eq!(pick_ids(&decide(&quiet_alone, &pool(4), 1)), vec![102, 100]);

    // Another profile names the hearing plugin as its scorer: that stage is
    // told the events, so the filter's place stands.
    let both = r#"{"apiVersion":"smg.policy/v1","plugins":{"hears":{}},
        "profiles":{"filters":{"filter":["hears"],"score":["least-requests"],"pick":"best"},
                    "scores":{"score":["hears"],"pick":"best"}},
        "bindings":[{"match":{"model":"small*"},"profile":"filters"},{"profile":"scores"}]}"#;
    let both: PolicySpec = serde_json::from_str(both).expect("a well-formed document");
    let built = both.validate_in(&stages, &[]);
    built.expect("a scorer's stage is told the events");

    // A host's own filter adapter over a hearing plugin, held as a stage.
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

/// A document with no `plugins` block reads and digests as it did, and a
/// block that names nothing is the same document. A host's adapter that
/// its catalog holds as a stage is named as before, with no block.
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

/// A plugin and the stages share one namespace: a plugin is refused under
/// a stage's name or another plugin's, and a stage under a plugin's.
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

/// A later document that changes a plugin's `failure` word builds anew the
/// profiles that name the plugin: a kept stage would fail by the word
/// before. A profile that names another plugin keeps its stages, so that
/// plugin's stage stands and hears on. A later document that writes the
/// block again keeps every profile.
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
    // Two profiles, a plugin each: `p` decides the cases' requests.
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

/// A document of two profiles that name the plugin `hears` under `score`:
/// `kept` beside a stock picker, and `anew` beside the plugin `other`, whose
/// entry is `word`. `kept` decides the cases' requests.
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

/// A plugin that hears leases is told a lease's word once after an apply
/// that keeps one of its profiles and builds another anew: not twice, and
/// not never. The profile built anew names a second plugin, whose entry
/// changed. Held where the kept profile is built first of the two, and
/// where the one built anew is: the plugin's observer stands in the one
/// built first.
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
        // One word of a lease, told to the engine in force: how often the
        // plugin heard it.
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

/// A lease in flight across such an apply is told on to its end: the
/// plugin hears the lease's dispatch and its release. A plugin hears
/// through its first `score` place, with the profiles taken in name order.
/// Where the apply kept that place, the stage that heard the issue hears
/// on. Where that place is in the profile built anew, the new stage of the
/// plugin's name takes over the hearing, though the other profile that
/// names the plugin is kept.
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

    /// One request and the list its host lends.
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
