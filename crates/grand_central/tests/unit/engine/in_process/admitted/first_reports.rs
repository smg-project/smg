//! The cases of a host's wait for the engine's first load report of each
//! worker that a load limit counts by its report
//! ([`InProcess::load_report_wait`], [`InProcess::holds_load_report`]).

use std::{collections::HashMap, time::Duration};

use serde_json::{json, Value};
use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};

use super::{admitting, hosted, pool, stock, url, MODEL};
use crate::engine::in_process::{task::tests::publish_reports, InProcess};

/// The engine of the stock `round_robin` document whose admission holds
/// `metrics` to four a worker, its reports stale past 15 seconds.
fn limited_by(metrics: &[&str]) -> &'static InProcess {
    let metrics: Vec<Value> = metrics.iter().map(|name| json!({ "name": name })).collect();
    let load_limits = json!({ "single": [{ "limit": 4, "metrics": metrics }] });
    let mut document = admitting(stock("round_robin"), 1, load_limits);
    document.view.max_report_age_ms = Some(15_000);
    hosted(&document)
}

/// One report of no queue for each worker at the places `at`.
fn reported(at: &[usize]) -> HashMap<String, WorkerLoadResponse> {
    let report = |&at: &usize| (url(at), one_rank_load_reqs_only(0, 0.0, 0.0));
    at.iter().map(report).collect()
}

#[test]
fn a_load_limit_that_reads_reports_waits_the_report_age_for_each_worker() {
    let engine = limited_by(&["load.running", "sent.requests"]);
    let workers = pool(2);
    assert_eq!(
        engine.load_report_wait(MODEL),
        Some(Duration::from_secs(15))
    );
    assert!(!engine.holds_load_report(&workers[0]), "no snapshot kept");
    publish_reports(engine, &reported(&[0]));
    assert!(engine.holds_load_report(&workers[0]));
    assert!(!engine.holds_load_report(&workers[1]));
}

#[test]
fn a_document_whose_load_limits_read_no_report_waits_for_none() {
    assert_eq!(limited_by(&["sent.requests"]).load_report_wait(MODEL), None);
    let plain = hosted(&stock("round_robin"));
    assert_eq!(plain.load_report_wait(MODEL), None, "no admission");
}

#[cfg(feature = "follower")]
#[test]
fn a_host_that_asks_a_controller_waits_for_no_report() {
    let engine = limited_by(&["load.running", "sent.requests"]);
    engine.asks_a_controller();
    assert_eq!(engine.load_report_wait(MODEL), None);
}
