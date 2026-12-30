use std::sync::OnceLock;

use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use smg_grand_central::document::{AppliedSpec, PolicySpec, ShadowSpec};

/// Installed once for records made on threads no local recorder covers (the blocking pool); every
/// other test keeps its own local recorder, which takes precedence on its thread.
pub(crate) fn global_recorder() -> &'static PrometheusHandle {
    static HANDLE: OnceLock<PrometheusHandle> = OnceLock::new();
    HANDLE.get_or_init(|| {
        PrometheusBuilder::new()
            .install_recorder()
            .expect("the lib test binary's one global recorder")
    })
}

/// The scrape a test renders under its own recorder, with the two
/// readers of it: the worker's test support owns them.
pub(crate) use smg_worker::test_support::assert_metric;
pub(crate) use smg_worker::test_support::{render_with_recorder, sorted_series};

pub(crate) fn shadowing_document() -> PolicySpec {
    let preset = |name| PolicySpec::preset(name).expect("a stock preset");
    let mut document = preset("round_robin");
    document.profiles.extend(preset("random").profiles);
    let mut ahead = document.bindings[0].clone();
    ahead.matcher.model = "another-model".to_owned();
    document.bindings[0].compare = Some(ShadowSpec::Profile("random".to_owned()));
    document.bindings.insert(0, ahead);
    document
}

pub(crate) fn shadowing_spec() -> AppliedSpec {
    AppliedSpec::validate(&shadowing_document()).expect("a valid policy document")
}

pub(crate) fn shadow_kinds(rendered: &str) -> [Option<u64>; 4] {
    side_kinds(rendered, 1, "single")
}

pub(crate) fn side_kinds(rendered: &str, binding: u32, side: &str) -> [Option<u64>; 4] {
    ["agreed", "other-target", "other-outcome", "skipped"].map(|kind| {
        let labels = [
            format!(r#"binding="{binding}""#),
            format!(r#"side="{side}""#),
            format!(r#"kind="{kind}""#),
        ];
        let of_kind = |line: &&str| {
            line.starts_with("smg_policy_compare_decisions_total{")
                && labels.iter().all(|label| line.contains(label.as_str()))
        };
        let line = rendered.lines().find(of_kind)?;
        line.rsplit(' ').next()?.parse().ok()
    })
}

pub(crate) fn fault_kinds(rendered: &str) -> [Option<u64>; 3] {
    ["decision", "event", "upkeep"].map(|kind| {
        let label = format!(r#"kind="{kind}""#);
        let of_kind =
            |line: &&str| line.starts_with("smg_policy_faults_total{") && line.contains(&label);
        let line = rendered.lines().find(of_kind)?;
        line.rsplit(' ').next()?.parse().ok()
    })
}

pub(crate) fn session_keys(rendered: &str) -> Option<u64> {
    const GAUGE: &str = "smg_manual_policy_cache_entries";
    let of_gauge = |line: &&str| {
        let rest = line.strip_prefix(GAUGE);
        rest.is_some_and(|rest| rest.starts_with([' ', '{']))
    };
    let mut samples = rendered.lines().filter(of_gauge);
    let sample = samples.next()?;
    assert_eq!(samples.next(), None, "one sample of the gauge");
    let (name, value) = sample.split_once(' ').expect("a name and a value");
    assert_eq!(name, GAUGE, "a sample with no label");
    Some(value.parse().expect("a whole number"))
}

pub(crate) fn worker_requests_total(rendered: &str, worker_url: &str, model: &str) -> u64 {
    let worker = format!(r#"worker="{worker_url}""#);
    let model = format!(r#"model="{model}""#);
    rendered
        .lines()
        .find(|line| {
            line.starts_with("smg_worker_requests_total{")
                && line.contains(&worker)
                && line.contains(&model)
        })
        .map_or(0, |line| {
            line.rsplit(' ')
                .next()
                .expect("counter value")
                .parse()
                .expect("integer counter")
        })
}
