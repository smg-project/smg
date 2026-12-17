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
    // No sample: a label no sample carries, a value no sample has, a name the page lacks.
    assert_eq!(sum("smg_worker_requests_total", &[("zone", "a")]), None);
    assert_eq!(
        sum("smg_worker_requests_total", &[("model", "other")]),
        None
    );
    assert_eq!(sum("smg_gone_total", &[]), None);
}

#[test]
fn a_matching_sample_cannot_satisfy_an_unsupported_metric() {
    let page = parse("jobs 1\n");
    for (word, value) in [("since", "start"), ("until", "end"), ("rose", "10")] {
        for value in [value, "null"] {
            let text = format!("{{ name: jobs, is: 1, {word}: {value} }}");
            let want = serde_yaml::from_str(&text).unwrap();
            assert_eq!(
                series(&want, &page, &str::to_string),
                Some(format!("`metric.{word}` is not supported yet")),
                "{text}"
            );
        }
    }
    let missing: Metric = serde_yaml::from_str("{ name: jobs, is: 1, of: null }").unwrap();
    assert_eq!(series(&missing, &page, &str::to_string), Some(null_of()));
    let named: Metric = serde_yaml::from_str("{ name: jobs, is: 1, of: g2 }").unwrap();
    assert_eq!(series(&named, &page, &str::to_string), None);
}

/// A label's value is the text the file holds, whatever a number it would read as.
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

/// The text format lets a tab stand between a sample's name and its value.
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
