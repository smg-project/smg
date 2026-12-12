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
