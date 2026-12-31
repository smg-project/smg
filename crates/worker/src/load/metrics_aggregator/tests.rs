use tracing_test::traced_test;

use super::{aggregate_metrics, MetricPack};

#[test]
#[traced_test]
fn parse_failure_warns_with_labels_and_byte_count_without_body() {
    let leading_sentinel = "sentinel_body_marker_xyz_987654321";
    let trailing_sentinel = "trailing_body_marker_abc_123456789";
    let bad_body = format!(
        "# HELP {leading_sentinel} should stay out of logs\n\
         {leading_sentinel} 1\n\
         not a valid prometheus line {{{{{{\n\
         {trailing_sentinel} 2\n"
    );
    let expected_bytes = bad_body.len();

    let bad_pack = MetricPack {
        labels: vec![(
            "worker_addr".to_string(),
            "http://bad-worker:8080".to_string(),
        )],
        metrics_text: bad_body,
    };
    let good_pack = MetricPack {
        labels: vec![(
            "worker_addr".to_string(),
            "http://good-worker:8080".to_string(),
        )],
        metrics_text: "# TYPE sglang:num_requests gauge\nsglang:num_requests 7\n".to_string(),
    };

    let output =
        aggregate_metrics(vec![bad_pack, good_pack]).expect("valid pack should still aggregate");
    assert!(output.contains("sglang:num_requests"), "output={output}");
    assert!(
        output.contains("worker_addr=\"http://good-worker:8080\""),
        "output={output}"
    );
    assert!(output.contains('7'), "output={output}");
    assert!(!output.contains(leading_sentinel), "output={output}");

    assert!(logs_contain("aggregate_metrics error when parsing text"));
    assert!(
        !logs_contain(leading_sentinel),
        "warning log must not include leading metrics body lines"
    );
    assert!(
        !logs_contain(trailing_sentinel),
        "warning log must not include trailing metrics body lines"
    );
    assert!(logs_contain("http://bad-worker:8080"));
    assert!(logs_contain(&format!("bytes={expected_bytes}")));
    assert!(logs_contain("err=ParseError"));
}

#[test]
fn all_malformed_packs_return_empty_output() {
    let bad_pack = MetricPack {
        labels: vec![("worker_addr".to_string(), "http://bad:8080".to_string())],
        metrics_text: "not a valid prometheus line {{{\n".to_string(),
    };
    let output = aggregate_metrics(vec![bad_pack]).expect("malformed packs are skipped");
    assert!(output.is_empty(), "output={output}");
}
