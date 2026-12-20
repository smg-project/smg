use std::time::Duration;

use smg::observability::metrics::Metrics;

use crate::metrics::recorder;

#[test]
fn worker_retry_backoff_renders_histogram_buckets() {
    let handle = recorder();

    Metrics::record_worker_retry_backoff(1, Duration::from_millis(60));
    Metrics::record_worker_retry_backoff(4, Duration::from_secs(2));

    let body = handle.render();
    let backoff_lines: Vec<&str> = body
        .lines()
        .filter(|line| line.contains("smg_worker_retry_backoff_seconds"))
        .collect();

    assert!(
        backoff_lines.contains(&"# TYPE smg_worker_retry_backoff_seconds histogram"),
        "backoff family is not a histogram:\n{}",
        backoff_lines.join("\n")
    );
    assert!(
        !backoff_lines.iter().any(|line| line.contains("quantile=")),
        "backoff family still renders summary quantiles:\n{}",
        backoff_lines.join("\n")
    );

    let bucket = |attempt: &str, le: &str| -> f64 {
        backoff_lines
            .iter()
            .find(|line| {
                line.starts_with("smg_worker_retry_backoff_seconds_bucket{")
                    && line.contains(&format!("attempt=\"{attempt}\""))
                    && line.contains(&format!("le=\"{le}\""))
            })
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| {
                panic!(
                    "no le=\"{le}\" bucket for attempt {attempt}:\n{}",
                    backoff_lines.join("\n")
                )
            })
    };
    assert_eq!(bucket("1", "0.05"), 0.0);
    assert_eq!(bucket("1", "0.1"), 1.0);
    assert_eq!(bucket("4", "1"), 0.0);
    assert_eq!(bucket("4", "2.5"), 1.0);
    assert_eq!(bucket("4", "+Inf"), 1.0);
    assert!(
        backoff_lines
            .iter()
            .any(|line| line.starts_with("smg_worker_retry_backoff_seconds_count{")),
        "no _count series:\n{}",
        backoff_lines.join("\n")
    );
}
