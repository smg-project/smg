//! This test binary declares no allocator, so the library's jemalloc is linked but unused and no
//! allocator gauges are published.

#![cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]

use smg::observability::metrics::{start_prometheus, PrometheusConfig};

#[test]
fn a_binary_on_another_allocator_publishes_no_allocator_gauge() {
    let handle = start_prometheus(PrometheusConfig {
        port: 0,
        host: "127.0.0.1".to_string(),
        duration_buckets: None,
    });
    let body = handle.render();

    let gauges: Vec<&str> = body
        .lines()
        .filter(|line| line.contains("smg_allocator_"))
        .collect();
    assert!(
        gauges.is_empty(),
        "an unused jemalloc published its statistics: {gauges:?}"
    );
}
