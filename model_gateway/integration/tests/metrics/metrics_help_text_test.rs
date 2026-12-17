//! Every `smg_*` family on `/metrics` carries its `# HELP` text.
//!
//! Drives the real exporter the way the gateway does: `start_prometheus`
//! installs the global recorder (so the descriptions have to land on the
//! installed recorder, not the no-op one that precedes it), the metrics server
//! serves the scrape, and a sample of families from every layer is recorded
//! before the scrape is parsed.
//!
//! The recorder is this binary's, installed once for all its tests (see
//! `recorder()` in the group's `mod.rs`).

use std::{collections::BTreeSet, time::Duration};

use smg::{
    observability::{
        metrics::{metrics_labels, Metrics},
        metrics_server::start_metrics_server,
    },
    server::connection_timeouts::ConnectionTimeouts,
};
use smg_worker::metrics::writers::{Metrics as WorkerMetrics, WorkerHandles};

use crate::metrics::recorder;

/// Names of the `smg_` families announced by `# <marker> <name> ...` lines.
fn families(body: &str, marker: &str) -> BTreeSet<String> {
    body.lines()
        .filter_map(|line| line.strip_prefix(marker))
        .filter_map(|rest| rest.split_whitespace().next())
        .filter(|name| name.starts_with("smg_"))
        .map(str::to_owned)
        .collect()
}

#[tokio::test]
async fn every_smg_family_has_help_text() {
    let handle = recorder();
    let (addr, _server) = start_metrics_server(
        handle,
        "127.0.0.1".to_string(),
        0,
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .expect("metrics server binds an ephemeral port");

    // One family per layer: router, policy, PD, worker protection, retry,
    // circuit breaker, KV events. The tokenizer families are recorded by the
    // scrape handler itself.
    let worker = "grpc://worker-a:50051";
    Metrics::record_upstream_send_retry("http");
    Metrics::record_response_not_stored("foreground", "record");
    Metrics::record_routing_key_source("header");
    Metrics::record_worker_manual_policy_branch("vacant");
    Metrics::record_worker_consistent_hashing_policy_branch("routing_key_hit");
    Metrics::record_worker_prefix_hash_policy_branch("ring_hit");
    WorkerMetrics::set_worker_routing_keys_active(&WorkerHandles::new(worker), 1);
    Metrics::record_pd_admission_queue_entered();
    Metrics::record_pd_admission_queue_exited();
    Metrics::record_pd_admission_wait_duration(Duration::from_millis(5));
    Metrics::record_pd_admission_wait();
    Metrics::record_pd_admission_shed();
    Metrics::record_worker_overload_shed("selection");
    Metrics::record_worker_retry("regular", "chat");
    WorkerMetrics::set_worker_health(worker, true);
    WorkerMetrics::set_worker_cb_state(worker, 0);
    WorkerMetrics::record_worker_cb_transition(worker, "closed", "open");
    // A worker of its own: the lag histogram test counts the samples on the workers it names.
    WorkerMetrics::record_kv_event_lag("grpc://worker-help:50051", 0.004);
    // A tenant of its own: tenant_token_metrics_test checks tenant-specific series on the shared recorder.
    Metrics::record_tenant_tokens(
        "tenant-help",
        "model-help",
        metrics_labels::ENDPOINT_CHAT,
        10,
        5,
        Some(2),
        None,
    );
    Metrics::record_tenant_usage_outcome(
        "tenant-help",
        "model-help",
        metrics_labels::ENDPOINT_CHAT,
        metrics_labels::USAGE_OUTCOME_REPORTED,
    );

    let body = smg::server::http_client()
        .get(format!("http://{addr}/metrics"))
        .send()
        .await
        .expect("metrics endpoint reachable")
        .text()
        .await
        .expect("metrics body");

    let typed = families(&body, "# TYPE ");
    let helped = families(&body, "# HELP ");
    assert!(
        typed.len() >= 15,
        "expected the recorded families on the scrape, got {}:\n{body}",
        typed.len()
    );
    let missing: Vec<&String> = typed.difference(&helped).collect();
    assert!(
        missing.is_empty(),
        "{} of {} smg_ families have no # HELP line: {missing:?}\n{body}",
        missing.len(),
        typed.len()
    );
}
