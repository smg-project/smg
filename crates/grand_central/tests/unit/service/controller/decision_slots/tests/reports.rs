//! Three requests per nonempty snapshot stay below the fixture's four-request limit per worker.

use super::*;

/// Only `idle` reports zero queued uncached tokens.
fn reports(idle: usize) -> Arc<LoadSnapshot> {
    let loads = ["w0", "w1", "w2"].iter().enumerate();
    let loads = loads.map(|(at, name)| {
        let load = if at == idle {
            one_rank_load(0, 0.1, 10.0)
        } else {
            one_rank_load(900_000, 0.9, 10.0)
        };
        (format!("http://{name}:8000"), load)
    });
    LoadSnapshot::from_loads_for_test(loads.collect())
}

/// The empty snapshot models loss of leadership. Only the third worker then has no leases.
#[tokio::test]
async fn a_decision_reads_the_reports_the_load_monitor_last_published() {
    let mut bed = bed(Some(preset("least_load", 1)), true, (2, 8), []);
    for (idle, ids) in [(0, 1..=3u8), (1, 4..=6)] {
        bed.loads.send_replace(reports(idle));
        for id in ids {
            let answer = bed.ask(frame(id, 100 + u64::from(id))).await;
            assert_eq!(picked(&answer), bed.workers[idle], "{answer:?}");
        }
    }
    bed.loads.send_replace(Arc::new(LoadSnapshot::default()));
    let answer = bed.ask(frame(7, 107)).await;
    assert_eq!(picked(&answer), bed.workers[2], "{answer:?}");
}

fn resident_reports(idle: usize) -> Arc<LoadSnapshot> {
    let loads = ["w0", "w1", "w2"].iter().enumerate();
    let loads = loads.map(|(at, name)| {
        let mut load = one_rank_load(0, 0.1, 10.0);
        load.loads[0].num_resident_tokens = Some(if at == idle { 0 } else { 900_000 });
        (format!("http://{name}:8000"), load)
    });
    LoadSnapshot::from_loads_for_test(loads.collect())
}

/// `resident-work` retains no report values. In-flight counts alone would pick three workers.
#[tokio::test]
async fn a_decision_under_the_resident_work_scorer_reads_the_monitors_reports() {
    let document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": { "p": {
                "score": [{ "resident-work": { "request_tokens": 512 } }],
                "pick": "best"
              } },
              "bindings": [{ "profile": "p" }]
            }"#,
    )
    .expect("a document of this build");
    let mut bed = bed(Some(applied(&document)), true, (2, 8), []);
    for (idle, ids) in [(0, 1..=3u8), (1, 4..=6)] {
        bed.loads.send_replace(resident_reports(idle));
        for id in ids {
            let answer = bed.ask(frame(id, 100 + u64::from(id))).await;
            assert_eq!(picked(&answer), bed.workers[idle], "{answer:?}");
        }
    }
}

/// The controller does not run the engine task that feeds stages retaining report values.
#[tokio::test]
async fn a_document_with_a_stage_that_keeps_reports_is_given_no_snapshot() {
    // At this 8-to-1 weight, a snapshot would send all three requests to the empty queue.
    let document: PolicySpec = serde_json::from_str(
        r#"{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "profiles": { "p": {
                "score": [
                  { "least-load": { "weight": 8 } },
                  "keeps-reports"
                ],
                "pick": "best"
              } },
              "bindings": [{ "profile": "p" }]
            }"#,
    )
    .expect("a document of this build");
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("keeps-reports", || Box::new(KeepsReports))
        .expect("a free name");
    let digest = document.digest().expect("the document digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage");
    let mut bed = bed(Some(spec), true, (2, 8), []);
    bed.loads.send_replace(reports(0));
    let mut named = Vec::new();
    for id in 1..=3u8 {
        let answer = bed.ask(frame(id, 100 + u64::from(id))).await;
        named.push(picked(&answer));
    }
    assert!(
        named[0] != named[1] && named[1] != named[2] && named[0] != named[2],
        "the picks followed a report: {named:?}"
    );
}
