#![cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]

use smg::observability::metrics::{start_prometheus, PrometheusConfig};

smg::stock_allocator!();

#[test]
fn a_binary_on_the_stock_allocator_publishes_its_gauges_untold() {
    use tikv_jemalloc_ctl::thread;

    // The thread-local counter avoids races with allocations from other tests.
    let allocated = thread::allocatedp::read().expect("thread allocation counter");
    let before = allocated.get();
    let allocation = std::hint::black_box(vec![0_u8; 1024 * 1024]);
    let after = allocated.get();
    assert!(after > before, "Rust allocation bypassed jemalloc");
    std::hint::black_box(&allocation);

    // The macro also exports the stock options; the allocator reads them at start.
    let arenas = tikv_jemalloc_ctl::opt::narenas::read().expect("the arenas option");
    assert_eq!(arenas, 16, "the stock options were not exported");

    let handle = start_prometheus(PrometheusConfig {
        port: 0,
        host: "127.0.0.1".to_string(),
        duration_buckets: None,
    });
    let body = handle.render();

    for metric in [
        "smg_allocator_allocated_bytes",
        "smg_allocator_active_bytes",
        "smg_allocator_resident_bytes",
        "smg_allocator_metadata_bytes",
    ] {
        assert!(
            body.lines().any(|line| line.starts_with(metric)),
            "allocator metric {metric} missing:\n{body}"
        );
    }
}
