use super::*;
use crate::{
    service::controller::{
        metrics::{LoadTotals, Metrics},
        readiness::State,
    },
    store::StoreStats,
    worker_host::EventIndexes,
};

const BRANCH_SERIES: &str = "smg_cache_aware_policy_branch_total";
const DECISION_SERIES: &str = "smg_selection_decisions_total";

fn scrape(counts: &DecideStats) -> String {
    Metrics::new().render(
        || State::Leader,
        &LoadTotals::default(),
        counts,
        StoreStats::default,
    )
}

fn lend_trees(bed: &Bed) {
    let objects = &bed.reads.objects;
    let tables = objects.kv_tables().expect("the holder keeps tables");
    let trees = objects.sent_trees().expect("the holder keeps trees");
    let indexes = EventIndexes::new(tables, objects, Arc::clone(&trees));
    bed.store.lend_cache_indexes(Arc::new(indexes));
}

fn lines_of<'a>(page: &'a str, prefix: &str) -> Vec<&'a str> {
    page.lines()
        .filter(|line| line.starts_with(prefix))
        .collect()
}

fn custom_cache_aware(profile_name: &str, generation: u64) -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    document.generation = generation;
    let profile = document
        .profiles
        .remove("cache_aware")
        .expect("cache_aware profile");
    document.profiles.insert(profile_name.to_owned(), profile);
    document.bindings[0].profile = Some(profile_name.into());
    let digest = document.digest().expect("digest");
    AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("valid custom cache-aware spec")
}

#[tokio::test]
async fn a_cache_aware_single_decision_exports_branch_and_outcome_on_controller_metrics() {
    let mut bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    lend_trees(&bed);
    let initial = scrape(&bed.counts);
    assert!(lines_of(&initial, BRANCH_SERIES).is_empty(), "{initial}");
    assert!(lines_of(&initial, DECISION_SERIES).is_empty(), "{initial}");

    let first = picked(&bed.ask(hashed(1, 100)).await);
    let after_miss = scrape(&bed.counts);
    assert_eq!(
        lines_of(&after_miss, BRANCH_SERIES),
        [
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="expected_wait_fallback"} 1"#
        ],
        "{after_miss}"
    );
    assert_eq!(
        lines_of(&after_miss, DECISION_SERIES),
        [r#"smg_selection_decisions_total{selection="engine",outcome="miss"} 1"#],
        "{after_miss}"
    );

    let second = picked(&bed.ask(hashed(2, 101)).await);
    assert_eq!(second, first, "the repeated prefix returns to its holder");
    let after_hit = scrape(&bed.counts);
    assert_eq!(
        lines_of(&after_hit, BRANCH_SERIES),
        [
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="tree_match"} 1"#,
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="expected_wait_fallback"} 1"#,
        ],
        "{after_hit}"
    );
    assert_eq!(
        lines_of(&after_hit, DECISION_SERIES),
        [
            r#"smg_selection_decisions_total{selection="engine",outcome="miss"} 1"#,
            r#"smg_selection_decisions_total{selection="engine",outcome="deepest_holder"} 1"#,
        ],
        "{after_hit}"
    );
}

#[tokio::test]
async fn an_event_indexed_controller_decision_exports_event_hit_and_miss_series() {
    let mut bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    lend_trees(&bed);
    let key = "http://events-holder:8000".to_owned();
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        wire_modes: WireModes::HTTP,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    };
    let holder = written_ready(&bed.store, &bed.reads.objects, facts);
    let tables = bed
        .reads
        .objects
        .kv_tables()
        .expect("the holder keeps tables");
    let chain: Vec<u64> = (1..=8).collect();
    assert_eq!(
        stored_chain(&tables, holder, 1, &chain),
        BatchOutcome::Applied
    );

    let hit = picked(&bed.ask(hashed(1, 100)).await);
    assert_eq!(hit, holder);

    let mut novel = hashed(2, 101);
    novel.facts.as_mut().expect("facts").block_hashes = (101..=108).collect();
    let _ = picked(&bed.ask(novel).await);

    let page = scrape(&bed.counts);
    assert_eq!(
        lines_of(&page, BRANCH_SERIES),
        [
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="event_hit"} 1"#,
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="event_miss"} 1"#,
        ],
        "{page}"
    );
    assert_eq!(
        lines_of(&page, DECISION_SERIES),
        [
            r#"smg_selection_decisions_total{selection="engine",outcome="miss"} 1"#,
            r#"smg_selection_decisions_total{selection="engine",outcome="deepest_holder"} 1"#,
        ],
        "{page}"
    );
}

#[tokio::test]
async fn non_cache_aware_decisions_leave_selection_series_absent_on_controller() {
    for name in ["power_of_two", "round_robin"] {
        let mut bed = bed(Some(preset(name, 1)), true, (1, 8), []);
        picked(&bed.ask(hashed(1, 100)).await);
        let page = scrape(&bed.counts);
        assert!(
            lines_of(&page, BRANCH_SERIES).is_empty(),
            "{name} should emit no branch series:\n{page}"
        );
        assert!(
            lines_of(&page, DECISION_SERIES).is_empty(),
            "{name} should emit no decision series:\n{page}"
        );
    }
}

#[tokio::test]
async fn custom_profile_names_share_bounded_engine_selection_label_on_controller() {
    let mut bed = bed(
        Some(custom_cache_aware("custom_alpha", 1)),
        true,
        (1, 8),
        [],
    );
    lend_trees(&bed);
    let _ = picked(&bed.ask(hashed(1, 100)).await);

    bed.store
        .apply(custom_cache_aware("custom_beta", 2))
        .expect("reload custom_beta");
    let _ = picked(&bed.ask(hashed(2, 101)).await);

    let page = scrape(&bed.counts);
    assert!(!page.contains("custom_alpha"), "{page}");
    assert!(!page.contains("custom_beta"), "{page}");
    assert_eq!(
        lines_of(&page, BRANCH_SERIES),
        [
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="tree_match"} 1"#,
            r#"smg_cache_aware_policy_branch_total{selection="engine",branch="expected_wait_fallback"} 1"#,
        ],
        "{page}"
    );
    assert_eq!(
        lines_of(&page, DECISION_SERIES),
        [
            r#"smg_selection_decisions_total{selection="engine",outcome="miss"} 1"#,
            r#"smg_selection_decisions_total{selection="engine",outcome="deepest_holder"} 1"#,
        ],
        "{page}"
    );
}

#[tokio::test]
async fn the_help_and_the_page_describe_the_controllers_selection_series() {
    let mut bed = bed(Some(preset("cache_aware", 1)), true, (1, 8), []);
    lend_trees(&bed);
    let _ = picked(&bed.ask(hashed(1, 100)).await);
    let page = scrape(&bed.counts);
    let docs = include_str!("../../../../../../docs/metrics.md");
    for name in [BRANCH_SERIES, DECISION_SERIES] {
        let help = page
            .lines()
            .find(|line| line.starts_with(&format!("# HELP {name} ")));
        assert!(
            help.is_some_and(|line| line.contains("selection=\"engine\"")),
            "{name}: {help:?}"
        );
        let row = docs
            .lines()
            .find(|line| line.starts_with(&format!("| `{name}` |")))
            .unwrap_or_else(|| panic!("missing doc row for {name}"));
        assert!(row.contains("selection=\"engine\""), "{row}");
    }
}
