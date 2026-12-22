use super::*;

const PAGE: &str = r#"
# HELP smg_worker_requests_total Requests sent to a worker.
# TYPE smg_worker_requests_total counter
smg_worker_requests_total{worker="http://127.0.0.1:7001",model="mock-model"} 19
smg_worker_requests_total{worker="http://127.0.0.1:7002",model="mock-model"} 1
smg_policy_spec_generation 1
smg_quoted{note="a \"quoted\" word, a back\\slash and a line\nbreak",other="x"} 2.5 1700000000000
smg_no_number{worker="a"} many
a line that is no sample
smg_unclosed{worker="a" 3
"#;

fn labels(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
        .collect()
}

#[test]
fn a_metrics_page_reads_into_its_samples() {
    let samples = parse(PAGE);
    let names: Vec<&str> = samples.iter().map(|sample| sample.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "smg_worker_requests_total",
            "smg_worker_requests_total",
            "smg_policy_spec_generation",
            "smg_quoted"
        ]
    );
    assert_eq!(
        samples[0],
        Sample {
            name: "smg_worker_requests_total".to_string(),
            labels: labels(&[("worker", "http://127.0.0.1:7001"), ("model", "mock-model")]),
            value: 19.0,
        }
    );
    assert!(samples[2].labels.is_empty());
    assert_eq!(
        samples[3].labels["note"],
        "a \"quoted\" word, a back\\slash and a line\nbreak"
    );
    assert_eq!(samples[3].value, 2.5);
}

#[test]
fn a_series_sums_the_samples_that_carry_every_label_named() {
    let samples = parse(PAGE);
    let sum = |name: &str, pairs: &[(&str, &str)]| sum(&samples, name, &labels(pairs));
    assert_eq!(sum("smg_worker_requests_total", &[]), Some(20.0));
    assert_eq!(
        sum("smg_worker_requests_total", &[("model", "mock-model")]),
        Some(20.0)
    );
    assert_eq!(
        sum(
            "smg_worker_requests_total",
            &[("worker", "http://127.0.0.1:7002")]
        ),
        Some(1.0)
    );
    assert_eq!(sum("smg_policy_spec_generation", &[]), Some(1.0));
    assert_eq!(sum("smg_worker_requests_total", &[("zone", "a")]), None);
    assert_eq!(
        sum("smg_worker_requests_total", &[("model", "other")]),
        None
    );
    assert_eq!(sum("smg_gone_total", &[]), None);
}

#[test]
fn null_or_mismatched_metric_keys_are_refused() {
    let page = parse("jobs 1\n");
    for (text, want) in [
        ("{ name: jobs, is: 1, of: null }", null_of()),
        (
            "{ name: jobs, is: 1, since: null }",
            "`metric.since` is null: name a mark, or leave the key out".to_string(),
        ),
        (
            "{ name: jobs, is: 1, until: null }",
            "`metric.until` is null: name a mark, or leave the key out".to_string(),
        ),
        (
            "{ name: jobs, is: 1, rose: null }",
            "`metric.rose` is null: name a value or range, or leave the key out".to_string(),
        ),
        (
            "{ name: jobs, is: 1, since: start }",
            "the metric `jobs` names `since` without `rose`".to_string(),
        ),
        (
            "{ name: jobs, rose: 1 }",
            "the metric `jobs` names `rose` without `since`".to_string(),
        ),
        (
            "{ name: jobs, since: start, rose: {} }",
            "the metric `jobs` has `rose` with neither `min` nor `max`".to_string(),
        ),
        (
            "{ name: jobs, since: start, rose: 1 }",
            "no metrics page was read at mark `start`".to_string(),
        ),
    ] {
        let metric: Metric = serde_yaml::from_str(text).unwrap();
        assert_eq!(
            series(&metric, &page, &str::to_string),
            Some(want),
            "{text}"
        );
    }
    let named: Metric = serde_yaml::from_str("{ name: jobs, is: 1, of: g2 }").unwrap();
    assert_eq!(series(&named, &page, &str::to_string), None);
}

#[test]
fn series_between_checks_deltas_missing_series_differences_and_nan() {
    let before = parse("jobs{k=\"a\"} 2\nother{k=\"a\"} 1\ndropped 5\nnan_before NaN\n");
    let after = parse(
        "jobs{k=\"a\"} 5\nother{k=\"a\"} 2\ncreated{k=\"a\"} 3\nnan_before 5\nnan_after NaN\n",
    );
    let check = |yaml: &str| {
        let want: Metric = serde_yaml::from_str(yaml).unwrap();
        series_between(&want, Some(&before), &after, &str::to_string)
    };
    assert_eq!(
        check("{ name: jobs, labels: { k: a }, since: m1, rose: 3 }"),
        None
    );
    assert_eq!(
        check("{ name: jobs, labels: { k: a }, since: m1, until: m2, rose: { min: 2, max: 4 }, is: 5 }"),
        None
    );
    // Missing at `since` counts as 0; unused label set of an existing family rose by 0.
    assert_eq!(
        check("{ name: created, labels: { k: a }, since: m1, rose: 3 }"),
        None
    );
    assert_eq!(
        check("{ name: jobs, labels: { k: unused }, since: m1, rose: 0 }"),
        None
    );
    assert_eq!(
        check("{ name: jobs, labels: { k: unused }, since: m1, rose: 1 }"),
        Some("jobs{k=\"unused\"} rose by 0 since `m1`, where the cell expects 1".to_string())
    );
    // Present at `since` but missing at later read fails as missing.
    assert_eq!(
        check("{ name: dropped, since: m1, until: m2, rose: 0 }"),
        Some("the metrics page at `m2` has no sample of dropped{}".to_string())
    );
    // Asymmetric rises (jobs +3, other +1) pin subtraction order: (5-2) - (2-1) = 2.
    assert_eq!(
        check("{ name: 'jobs{k=\"a\"} - other', labels: { k: a }, since: m1, rose: 2 }"),
        None
    );
    assert_eq!(
        check("{ name: 'jobs{k=\"a\"} - other', labels: { k: a }, since: m1, rose: -2 }"),
        Some(
            "jobs{k=\"a\"} - other{k=\"a\"} rose by 2 since `m1`, where the cell expects -2"
                .to_string()
        )
    );
    assert_eq!(
        check("{ name: 'jobs{k=\"a\"} - created', labels: { k: a }, since: m1, rose: 0 }"),
        None
    );
    // Value and rise findings are both reported when both fail.
    assert_eq!(
        check("{ name: jobs, labels: { k: a }, since: m1, until: m2, is: 4, rose: { min: 4 } }"),
        Some(
            "jobs{k=\"a\"} at `m2` reads 5, where the cell expects 4; \
             jobs{k=\"a\"} rose by 3 from `m1` to `m2`, where the cell expects at least 4"
                .to_string()
        )
    );
    assert_eq!(
        check("{ name: nan_before, since: m1, rose: 0 }"),
        Some("nan_before{} at `m1` reads NaN, which is no value".to_string())
    );
    assert_eq!(
        check("{ name: nan_after, since: m1, until: m2, rose: 0 }"),
        Some("nan_after{} at `m2` reads NaN, which is no value".to_string())
    );
}

#[test]
fn missing_at_both_reads_requires_metric_family_on_either_page() {
    let before = parse("jobs{k=\"a\"} 2\n");
    let after = parse("jobs{k=\"a\"} 2\n");
    let check = |yaml: &str| {
        let want: Metric = serde_yaml::from_str(yaml).unwrap();
        series_between(&want, Some(&before), &after, &str::to_string)
    };
    assert_eq!(
        check("{ name: jobs, labels: { k: unused }, since: m1, rose: 0 }"),
        None
    );
    assert_eq!(
        check("{ name: jobs, labels: { k: unused }, since: m1, rose: 1 }"),
        Some("jobs{k=\"unused\"} rose by 0 since `m1`, where the cell expects 1".to_string())
    );
    assert_eq!(
        check("{ name: typo_jobs, since: m1, rose: 0 }"),
        Some("the metrics page has no sample of typo_jobs{}".to_string())
    );
}

#[test]
fn a_label_value_out_of_quotes_reads_as_the_text_written() {
    let labels = |written: &str| {
        let text = format!("{{ name: jobs, labels: {{ {written} }}, is: 1 }}");
        serde_yaml::from_str::<Metric>(&text).map(|metric| metric.labels)
    };
    for written in [
        "0", "-1", "true", "True", "0x10", "+1", "0.50", "1e3", "+Inf", "~",
    ] {
        let read = labels(&format!("le: {written}")).unwrap();
        assert_eq!(read["le"], written, "{written}");
    }
    assert_eq!(labels("le: \"0.5\"").unwrap()["le"], "0.5");
    for (written, refusal) in [
        (
            "le: { not: x }",
            "the map `{ not: x }` is not supported yet",
        ),
        ("le: a, le: b", "`le` is written twice"),
    ] {
        let error = labels(written).expect_err(written).to_string();
        assert!(error.contains(refusal), "{written}: {error}");
    }
}

#[test]
fn a_tab_after_a_samples_name_reads_as_a_space_does() {
    let samples = parse("jobs\t3\njobs{queue=\"a\"}\t4\n");
    assert_eq!(
        samples,
        [
            Sample {
                name: "jobs".to_string(),
                labels: BTreeMap::new(),
                value: 3.0,
            },
            Sample {
                name: "jobs".to_string(),
                labels: labels(&[("queue", "a")]),
                value: 4.0,
            },
        ]
    );
}
