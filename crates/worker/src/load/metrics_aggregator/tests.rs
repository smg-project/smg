use openmetrics_parser::ParseError;
use tracing_test::traced_test;

use super::{aggregate_metrics, format_parse_error, MetricPack, MAX_PARSE_ERROR_BYTES};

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
    assert!(logs_contain("error=ParseError"));
    assert!(!logs_contain("truncated"));
}

#[test]
#[traced_test]
fn single_line_malformed_body_truncates_error_and_restores_colons() {
    let tail_sentinel = "single_line_tail_secret_999888777";
    let padding = "x".repeat(2_048);
    let single_line = format!("sglang:bad_metric {{{padding}}} {tail_sentinel}");
    let expected_bytes = single_line.len();
    let bad_pack = MetricPack {
        labels: vec![(
            "worker_addr".to_string(),
            "http://single-line:8080".to_string(),
        )],
        metrics_text: single_line,
    };

    let output = aggregate_metrics(vec![bad_pack]).expect("malformed single-line pack skipped");
    assert!(output.is_empty(), "output={output}");

    assert!(logs_contain("aggregate_metrics error when parsing text"));
    assert!(logs_contain("http://single-line:8080"));
    assert!(logs_contain(&format!("bytes={expected_bytes}")));
    assert!(logs_contain("error=ParseError"));
    assert!(logs_contain("sglang:bad_metric"));
    assert!(!logs_contain("xsmgcolon"));
    assert!(logs_contain("truncated"));
    assert!(
        !logs_contain(tail_sentinel),
        "truncated single-line error must not leak tail bytes"
    );
}

#[test]
fn format_parse_error_respects_exact_cap_and_utf8_boundaries() {
    let wrapper_len = format!("{:?}", ParseError::InvalidMetric(String::new())).len();
    let at_cap = ParseError::InvalidMetric("a".repeat(MAX_PARSE_ERROR_BYTES - wrapper_len));
    let formatted_at_cap = format_parse_error(&at_cap, "xsmgcolon0z");
    assert_eq!(formatted_at_cap.len(), MAX_PARSE_ERROR_BYTES);
    assert!(!formatted_at_cap.contains("truncated"));

    let over_cap = ParseError::InvalidMetric("a".repeat(MAX_PARSE_ERROR_BYTES - wrapper_len + 1));
    let formatted_over = format_parse_error(&over_cap, "xsmgcolon0z");
    assert!(formatted_over.contains("truncated"));
    assert!(formatted_over.contains(&format!("{} bytes total", MAX_PARSE_ERROR_BYTES + 1)));

    // Multi-byte UTF-8 character straddling MAX_PARSE_ERROR_BYTES must truncate on a char boundary.
    let open_len = format!("{:?}", ParseError::InvalidMetric(String::new()))
        .find('"')
        .expect("opening quote")
        + 1;
    let utf8_edge = ParseError::InvalidMetric(format!(
        "{}€tail",
        "a".repeat(MAX_PARSE_ERROR_BYTES - open_len - 1)
    ));
    let formatted_utf8 = format_parse_error(&utf8_edge, "xsmgcolon0z");
    assert!(formatted_utf8.contains("truncated"));
    assert!(!formatted_utf8.contains('€'));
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
