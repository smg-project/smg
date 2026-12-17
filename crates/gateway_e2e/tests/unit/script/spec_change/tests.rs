use std::{
    fs,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use anyhow::anyhow;

use super::*;
use crate::{
    bed::tests::{bed_of, metrics_of, with_spec, writing},
    cell::SPEC_FILE,
    http,
};

fn spec_page(generation: u64, applied: u64, rejected: u64) -> String {
    let body = format!(
        "smg_policy_spec_generation {generation}\n\
         smg_policy_spec_apply_total{{result=\"applied\"}} {applied}\n\
         smg_policy_spec_apply_total{{result=\"rejected\"}} {rejected}\n"
    );
    format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
         connection: close\r\n\r\n{body}",
        body.len()
    )
}

#[tokio::test]
async fn an_accepted_spec_publishes_its_bytes_and_waits_for_next_generation_and_apply() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join(SPEC_FILE), b"old spec\n").unwrap();
    let reads = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&reads);
    // Read 0: baseline; read 1: still old; read 2: mid-apply (generation moved, applied not yet);
    // read 3+: both advanced.
    let page = move |read: usize| {
        seen.fetch_max(read + 1, Ordering::SeqCst);
        match read {
            0 | 1 => spec_page(1, 1, 0),
            2 => spec_page(2, 1, 0),
            _ => spec_page(2, 2, 0),
        }
    };
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", writing(page));
    with_spec(
        &mut bed,
        dir.path().to_path_buf(),
        "spec-2.yaml",
        b"new spec\n",
    );
    let change = SpecChange {
        file: "spec-2.yaml".to_string(),
        refused: false,
    };
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let edit = run_within(
        &change,
        3,
        Duration::from_secs(5),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap()
    .expect("accepted spec change records before/after snapshots");
    assert_eq!(edit.step_index, 3);
    assert_eq!(
        metrics::sum(&edit.before_page, SPEC_GENERATION, &BTreeMap::new()),
        Some(1.0)
    );
    assert_eq!(
        metrics::sum(&edit.after_page, SPEC_GENERATION, &BTreeMap::new()),
        Some(2.0)
    );
    assert!(edit.after_at >= edit.before_at);
    assert_eq!(fs::read(dir.path().join(SPEC_FILE)).unwrap(), b"new spec\n");
    assert!(reads.load(Ordering::SeqCst) >= 4);
}

#[tokio::test]
async fn a_refused_spec_waits_for_rejected_while_generation_and_applied_hold() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join(SPEC_FILE), b"old spec\n").unwrap();
    let page = |read: usize| {
        if read < 2 {
            spec_page(1, 1, 0)
        } else {
            spec_page(1, 1, 1)
        }
    };
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", writing(page));
    with_spec(
        &mut bed,
        dir.path().to_path_buf(),
        "bad.yaml",
        b"broken: [\n",
    );
    let change = SpecChange {
        file: "bad.yaml".to_string(),
        refused: true,
    };
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let edit = run_within(
        &change,
        1,
        Duration::from_secs(5),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap();
    assert!(edit.is_none());
    assert_eq!(
        fs::read(dir.path().join(SPEC_FILE)).unwrap(),
        b"broken: [\n"
    );
}

#[tokio::test]
async fn an_unexpected_refusal_or_apply_fails_immediately() {
    let dir = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();
    let mut open = JoinSet::new();

    // Expected apply, got refusal.
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|read| if read == 0 {
            spec_page(1, 1, 0)
        } else {
            spec_page(1, 1, 1)
        })
    );
    with_spec(&mut bed, dir.path().to_path_buf(), "spec-2.yaml", b"bad\n");
    let accept = SpecChange {
        file: "spec-2.yaml".to_string(),
        refused: false,
    };
    let error = run_within(
        &accept,
        0,
        Duration::from_secs(5),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap_err();
    let text = format!("{error:#}");
    assert!(text.contains("refused `spec-2.yaml`"), "{text}");

    // Expected refusal, got apply.
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(|read| if read == 0 {
            spec_page(1, 1, 0)
        } else {
            spec_page(2, 2, 0)
        })
    );
    with_spec(&mut bed, dir.path().to_path_buf(), "bad.yaml", b"good\n");
    let refuse = SpecChange {
        file: "bad.yaml".to_string(),
        refused: true,
    };
    let error = run_within(
        &refuse,
        0,
        Duration::from_secs(5),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap_err();
    let text = format!("{error:#}");
    assert!(
        text.contains("applied `bad.yaml`, where the cell expects a refusal"),
        "{text}"
    );
}

#[tokio::test]
async fn a_spec_change_fails_on_timeout_missing_metrics_and_failed_open_request() {
    let dir = tempfile::tempdir().unwrap();
    let client = http::client().unwrap();

    // Timeout when metrics never move.
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", writing(|_| spec_page(1, 1, 0)));
    with_spec(&mut bed, dir.path().to_path_buf(), "spec-2.yaml", b"same\n");
    let change = SpecChange {
        file: "spec-2.yaml".to_string(),
        refused: false,
    };
    let mut open = JoinSet::new();
    let error = run_within(
        &change,
        0,
        Duration::from_millis(150),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap_err();
    let text = format!("{error:#}");
    assert!(
        text.contains("within 150 ms the gateway did not apply `spec-2.yaml`"),
        "{text}"
    );

    // Missing spec metrics on the page.
    let empty = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", writing(move |_| empty.to_string()));
    with_spec(&mut bed, dir.path().to_path_buf(), "spec-2.yaml", b"new\n");
    let error = run_within(
        &change,
        0,
        Duration::from_secs(1),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap_err();
    assert!(format!("{error:#}").contains(SPEC_GENERATION), "{error:#}");

    // Failed open request interrupts the wait immediately.
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", writing(|_| spec_page(1, 1, 0)));
    with_spec(&mut bed, dir.path().to_path_buf(), "spec-2.yaml", b"new\n");
    open.spawn(async {
        Err(Failure::Behavior(anyhow!(
            "`held`: open request 1 ended with status 503"
        )))
    });
    let error = run_within(
        &change,
        0,
        Duration::from_secs(5),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap_err();
    assert_eq!(
        format!("{error:#}"),
        "`held`: open request 1 ended with status 503"
    );
}

#[tokio::test]
async fn an_accepted_spec_captures_a_fresh_post_apply_snapshot_for_the_same_generation() {
    let page_with = |generation: u64, applied: u64, extra: &str| {
        let body = format!(
            "smg_policy_spec_generation {generation}\n\
             smg_policy_spec_apply_total{{result=\"applied\"}} {applied}\n\
             smg_policy_spec_apply_total{{result=\"rejected\"}} 0\n\
             {extra}"
        );
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    };
    let new_row =
        "smg_policy_admission_rate_limit_requests_total{admission=\"rpm\",rate_limit=\"0\",result=\"passed\"} 0\n";
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join(SPEC_FILE), b"old spec\n").unwrap();
    let reads = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&reads);
    // Read 0: baseline gen 1; read 1: gen 2 already visible while admissions still came from gen 1;
    // read 2: fresh scrape at gen 2 containing the newly added rate-limit row.
    let page = move |read: usize| {
        seen.fetch_max(read + 1, Ordering::SeqCst);
        match read {
            0 => page_with(1, 1, ""),
            1 => page_with(2, 2, ""),
            _ => page_with(2, 2, new_row),
        }
    };
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!("{}/metrics", writing(page));
    with_spec(
        &mut bed,
        dir.path().to_path_buf(),
        "spec-2.yaml",
        b"new spec\n",
    );
    let change = SpecChange {
        file: "spec-2.yaml".to_string(),
        refused: false,
    };
    let client = http::client().unwrap();
    let mut open = JoinSet::new();
    let edit = run_within(
        &change,
        1,
        Duration::from_secs(5),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap()
    .expect("accepted spec edit returns snapshots");
    let labels = BTreeMap::from([
        ("admission".to_string(), "rpm".to_string()),
        ("rate_limit".to_string(), "0".to_string()),
        ("result".to_string(), "passed".to_string()),
    ]);
    assert_eq!(
        metrics::sum(
            &edit.after_page,
            "smg_policy_admission_rate_limit_requests_total",
            &labels,
        ),
        Some(0.0),
        "post-edit snapshot must come from a fresh scrape after generation/applied advance"
    );
    assert!(reads.load(Ordering::SeqCst) >= 3);

    // If the generation advances again between confirmation and the fresh scrape, keep scraping
    // until two consecutive reads agree on the same passing generation.
    let mut bed = bed_of(&[]);
    *metrics_of(&mut bed) = format!(
        "{}/metrics",
        writing(move |read| match read {
            0 => page_with(1, 1, ""),
            1 => page_with(2, 2, ""),
            2 => page_with(3, 3, ""),
            _ => page_with(3, 3, new_row),
        })
    );
    with_spec(
        &mut bed,
        dir.path().to_path_buf(),
        "spec-2.yaml",
        b"new spec\n",
    );
    let edit = run_within(
        &change,
        1,
        Duration::from_secs(5),
        Instant::now(),
        &mut bed,
        &client,
        &mut open,
    )
    .await
    .unwrap()
    .expect("accepted spec edit returns snapshots");
    assert_eq!(
        metrics::sum(&edit.after_page, SPEC_GENERATION, &BTreeMap::new()),
        Some(3.0)
    );
    assert_eq!(
        metrics::sum(
            &edit.after_page,
            "smg_policy_admission_rate_limit_requests_total",
            &labels,
        ),
        Some(0.0)
    );
}
