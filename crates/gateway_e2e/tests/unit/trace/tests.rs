use super::*;
use crate::{bed::tests::writing, cell, http, metrics, receipts::Receipts};

#[test]
fn trace_reads_controller_and_local_fallback_counts_from_metrics() {
    let page = metrics::parse(
        r#"
smg_worker_selection_total{policy="controller",connection_mode="http"} 8
smg_worker_selection_total{policy="default",connection_mode="http"} 2
smg_policy_placed_without_controller_total{reason="late"} 1
smg_policy_placed_without_controller_total{reason="no-session"} 1
smg_policy_sheds_total{reason="flow-limit",name="admission"} 1
"#,
    );
    let trace = Trace::from_metrics(&page);
    assert_eq!(trace.by_controller, 8);
    assert_eq!(trace.placed_locally(), 2);
    assert_eq!(trace.shed_locally(), 1);
    assert_eq!(trace.without_controller["late"], 1);
    assert_eq!(trace.without_controller["no-session"], 1);
    assert_eq!(trace.local_sheds["flow-limit/admission"], 1);

    let findings = check_controller(&trace);
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("placed 2 request(s) without its controller")
            && findings[0].contains("late=1")
            && findings[0].contains("no-session=1"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("refused 1 request(s) without its controller")
            && findings[1].contains("flow-limit/admission=1"),
        "{findings:?}"
    );
}

#[test]
fn controller_only_decisions_produce_no_findings() {
    let page = metrics::parse(
        r#"
smg_worker_selection_total{policy="controller",connection_mode="grpc"} 10
"#,
    );
    let trace = Trace::from_metrics(&page);
    assert_eq!(trace.by_controller, 10);
    assert_eq!(trace.placed_locally(), 0);
    assert_eq!(trace.shed_locally(), 0);
    assert!(check_controller(&trace).is_empty());
}

#[test]
fn explain_local_decision_fails_controller_check() {
    let mut trace = Trace::default();
    assert!(check_controller(&trace).is_empty());

    trace.explained_locally.insert("e2e-2-burst".to_string());
    let findings = check_controller(&trace);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("1 local decision(s)") && findings[0].contains("`e2e-2-burst`"),
        "{findings:?}"
    );

    let mut ambiguous = Trace::default();
    ambiguous.explained_ambiguous.insert("shared".to_string());
    let findings = check_controller(&ambiguous);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("shared lookup key(s)") && findings[0].contains("`shared`"),
        "{findings:?}"
    );
}

#[test]
fn spec_explain_sample_and_local_fallback_expectation_detection() {
    assert_eq!(spec_explain_sample(b"apiVersion: smg.policy/v1\n"), None);
    assert_eq!(spec_explain_sample(b"explain: { sample: 0 }\n"), None);
    assert_eq!(spec_explain_sample(b"explain: { sample: 1 }\n"), Some(1));
    assert_eq!(spec_explain_sample(b"explain: { sample: 4 }\n"), Some(4));

    let expect_none = cell::parse(
        "
shows: A cell.
workers: [{ name: a }]
script: [{ send: { as: one } }]
expect:
  - answers: { of: one, status: 200 }
  - metric: { name: smg_policy_placed_without_controller_total, is: 0 }
",
    )
    .unwrap();
    assert!(!expects_local_placement_for(
        &expect_none.expect,
        "gateway",
        true
    ));

    let expect_local = cell::parse(
        "
shows: A cell.
workers: [{ name: a }]
script: [{ send: { as: one } }]
expect:
  - answers: { of: one, status: 200 }
  - metric: { name: smg_policy_placed_without_controller_total, min: 1 }
",
    )
    .unwrap();
    assert!(expects_local_placement_for(
        &expect_local.expect,
        "gateway",
        true
    ));
}

#[tokio::test]
async fn explain_requests_records_gateway_hits_and_leaves_misses_unclassified() {
    let gateway = writing(|number| match number {
        0 => {
            let body = r#"{"outcome":"pick"}"#;
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        }
        _ => {
            let body = r#"{"error":"No decision of that request id is in the ring","code":"DECISION_NOT_KEPT"}"#;
            format!(
                "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        }
    });
    let mut receipts = Receipts::default();
    let local_id = receipts.issue("burst", 0, None, false, Some("req/with/slash"), None);
    let remote_id = receipts.issue("burst", 1, None, false, None, None);
    // Direct sends to a worker are skipped.
    receipts.issue("direct", 0, Some("a"), false, None, None);

    let client = http::client().unwrap();
    let explained = explain_requests(&gateway, &client, &receipts)
        .await
        .unwrap();
    assert!(explained.locally.contains(&local_id));
    assert!(!explained.locally.contains(&remote_id));
    assert_eq!(explained.locally.len(), 1);
    assert!(explained.ambiguous.is_empty());
}

#[tokio::test]
async fn explain_requests_checks_rid_when_gateway_ring_keys_body_rid() {
    let gateway = writing(|number| match number {
        // First lookup by `x-request-id` misses; second lookup by `rid` hits.
        0 => {
            let body = r#"{"error":"No decision of that request id is in the ring","code":"DECISION_NOT_KEPT"}"#;
            format!(
                "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        }
        _ => {
            let body = r#"{"outcome":"pick"}"#;
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        }
    });
    let mut receipts = Receipts::default();
    let id = receipts.issue("burst", 0, None, false, None, Some("rid-local"));
    let client = http::client().unwrap();
    let explained = explain_requests(&gateway, &client, &receipts)
        .await
        .unwrap();
    assert!(explained.locally.contains(&id));
    assert!(explained.ambiguous.is_empty());
}

#[tokio::test]
async fn explain_requests_fails_on_explain_sample_off_and_grand_central_off() {
    let client = http::client().unwrap();
    for code in ["EXPLAIN_SAMPLE_OFF", "GRAND_CENTRAL_OFF"] {
        let body = format!(r#"{{"error":"explain disabled","code":"{code}"}}"#);
        let gateway = writing(move |_| {
            format!(
                "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        });
        let mut receipts = Receipts::default();
        receipts.issue("burst", 0, None, false, None, None);
        let err = explain_requests(&gateway, &client, &receipts)
            .await
            .expect_err(code);
        assert!(format!("{err:#}").contains(code), "{code}: {err:#}");
    }
}

#[tokio::test]
async fn explain_requests_skips_empty_rid_and_refuses_dot_segment_ids() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let hits = Arc::new(AtomicUsize::new(0));
    let seen_hits = Arc::clone(&hits);
    let gateway = writing(move |_| {
        seen_hits.fetch_add(1, Ordering::SeqCst);
        let body = r#"{"error":"No decision of that request id is in the ring","code":"DECISION_NOT_KEPT"}"#;
        format!(
            "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut receipts = Receipts::default();
    receipts.issue("burst", 0, None, false, None, Some(""));
    let client = http::client().unwrap();
    explain_requests(&gateway, &client, &receipts)
        .await
        .unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 1);

    for bad in ["", ".", ".."] {
        assert!(
            explain_url("http://127.0.0.1:8000", bad).is_err(),
            "expected error for `{bad}`"
        );
    }
}

#[tokio::test]
async fn explain_requests_leaves_decision_not_kept_unclassified() {
    let gateway = writing(|_| {
        let body = r#"{"error":"No decision of that request id is in the ring","code":"DECISION_NOT_KEPT"}"#;
        format!(
            "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut receipts = Receipts::default();
    let missed = receipts.issue("burst", 0, None, false, None, None);
    let client = http::client().unwrap();
    let explained = explain_requests(&gateway, &client, &receipts)
        .await
        .unwrap();
    assert!(!explained.locally.contains(&missed), "{explained:?}");
    assert!(explained.ambiguous.is_empty(), "{explained:?}");
}

#[tokio::test]
async fn explain_requests_queries_echoed_id_when_rebound() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::mpsc,
    };

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let gateway = format!("http://{}", listener.local_addr().unwrap());
    let (path_tx, path_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0_u8; 4096];
        let n = stream.read(&mut buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&buf[..n]);
        let first_line = req.lines().next().unwrap_or_default().to_string();
        let _ = path_tx.send(first_line);
        let body = r#"{"outcome":"pick"}"#;
        let reply = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(reply.as_bytes());
    });
    let mut receipts = Receipts::default();
    let stable_id = receipts.issue("burst", 0, None, false, None, None);
    receipts.rebind("burst", 0, "echoed-id-1");
    let client = http::client().unwrap();
    let explained = explain_requests(&gateway, &client, &receipts)
        .await
        .unwrap();
    let req_line = path_rx.recv().unwrap();
    assert!(
        req_line.starts_with("GET /policy/explain/echoed-id-1 "),
        "{req_line}"
    );
    assert!(explained.locally.contains(&stable_id));
    assert!(explained.ambiguous.is_empty());
}

#[tokio::test]
async fn shared_lookup_key_does_not_attribute_one_decision_to_multiple_requests() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    let hits = Arc::new(AtomicUsize::new(0));
    let seen_hits = Arc::clone(&hits);
    let gateway = writing(move |_| {
        seen_hits.fetch_add(1, Ordering::SeqCst);
        let body = r#"{"outcome":"pick"}"#;
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut receipts = Receipts::default();
    let routed = receipts.issue("routed", 0, None, false, None, None);
    let missed = receipts.issue("missed", 0, None, false, None, None);
    receipts.rebind("routed", 0, "shared");
    receipts.rebind("missed", 0, "shared");
    let client = http::client().unwrap();
    let explained = explain_requests(&gateway, &client, &receipts)
        .await
        .unwrap();
    assert!(
        !explained.locally.contains(&routed) && !explained.locally.contains(&missed),
        "shared lookup key must not attribute one gateway decision to both requests: {explained:?}"
    );
    assert_eq!(explained.ambiguous, BTreeSet::from(["shared".to_string()]));
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn fallback_expectation_on_one_gateway_does_not_exempt_another_gateway() {
    use std::path::PathBuf;

    use crate::bed::tests::{add_gateway, bed_of};

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    add_gateway(
        &mut bed,
        "g2",
        "http://127.0.0.1:7100",
        "http://127.0.0.1:7101/metrics",
    );
    let loaded = Loaded {
        name: "controller/per-gateway-fallback".to_string(),
        dir: PathBuf::new(),
        cell: cell::parse(
            "
shows: A fallback expectation on gateway does not exempt g2.
controller: { replicas: [c1] }
gateways: [gateway, g2]
workers: [{ name: a }]
script:
  - send: { as: one, via: gateway }
  - send: { as: two, via: g2 }
expect:
  - answers: { of: one, status: 200 }
  - answers: { of: two, status: 200 }
  - metric: { name: smg_policy_placed_without_controller_total, of: gateway, min: 1 }
",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let g1_page = metrics::parse("smg_policy_placed_without_controller_total{reason=\"late\"} 1\n");
    let g2_page = metrics::parse("smg_policy_placed_without_controller_total{reason=\"late\"} 1\n");
    let client = http::client().unwrap();
    let (trace, findings) = check(
        &loaded,
        &Receipts::default(),
        &bed,
        &client,
        &[("gateway", g1_page.as_slice()), ("g2", g2_page.as_slice())],
    )
    .await;
    assert_eq!(trace.unwrap().placed_locally(), 2);
    assert!(
        !findings.is_empty(),
        "unexpected fallback on g2 must be reported when only gateway is exempted"
    );
    assert!(
        findings.iter().any(|finding| finding.contains("`g2`")),
        "{findings:?}"
    );
    assert!(
        !findings.iter().any(|finding| finding.contains("`gateway`")),
        "{findings:?}"
    );
    // An `of: each` expectation exempts both gateways.
    let each = cell::parse(
        "
shows: Each gateway is exempted by of each.
controller: { replicas: [c1] }
gateways: [gateway, g2]
workers: [{ name: a }]
script:
  - send: { as: one, via: gateway }
  - send: { as: two, via: g2 }
expect:
  - answers: { of: one, status: 200 }
  - answers: { of: two, status: 200 }
  - metric: { name: smg_policy_placed_without_controller_total, of: each, min: 1 }
",
    )
    .unwrap();
    assert!(expects_local_placement_for(&each.expect, "gateway", true));
    assert!(expects_local_placement_for(&each.expect, "g2", false));
    // Omitting `of` exempts only the first gateway.
    let omitted = cell::parse(
        "
shows: Omitted of exempts only the first gateway.
controller: { replicas: [c1] }
gateways: [gateway, g2]
workers: [{ name: a }]
script:
  - send: { as: one, via: gateway }
  - send: { as: two, via: g2 }
expect:
  - answers: { of: one, status: 200 }
  - answers: { of: two, status: 200 }
  - metric: { name: smg_policy_placed_without_controller_total, min: 1 }
",
    )
    .unwrap();
    assert!(expects_local_placement_for(
        &omitted.expect,
        "gateway",
        true
    ));
    assert!(!expects_local_placement_for(&omitted.expect, "g2", false));
}

#[tokio::test]
async fn explain_requests_scopes_shared_rid_per_gateway() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        path::PathBuf,
    };

    use crate::bed::tests::{add_gateway, bed_of, gateway_of};

    let explain_server = || {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for _ in 0..4 {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or_default();
                let reply = if first.starts_with("GET /policy/explain/shared-rid ") {
                    let body = r#"{"outcome":"pick"}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                         connection: close\r\n\r\n{body}",
                        body.len()
                    )
                } else {
                    let body = r#"{"error":"missing","code":"DECISION_NOT_KEPT"}"#;
                    format!(
                        "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                         connection: close\r\n\r\n{body}",
                        body.len()
                    )
                };
                let _ = stream.write_all(reply.as_bytes());
            }
        });
        addr
    };

    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed) = explain_server();
    add_gateway(
        &mut bed,
        "g2",
        &explain_server(),
        "http://127.0.0.1:7101/metrics",
    );
    let loaded = Loaded {
        name: "controller/per-gateway-explain".to_string(),
        dir: PathBuf::new(),
        cell: cell::parse(
            "
shows: Independent gateways reusing rid stay attributable per gateway.
gateways: [gateway, g2]
workers: [{ name: a }]
script:
  - send: { as: one, via: gateway, body: { model: mock-model, rid: shared-rid, messages: [] } }
  - send: { as: two, via: g2, body: { model: mock-model, rid: shared-rid, messages: [] } }
expect:
  - answers: { of: one, status: 200 }
  - answers: { of: two, status: 200 }
",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let mut receipts = Receipts::default();
    let id1 = receipts.issue("one", 0, None, false, None, Some("shared-rid"));
    receipts.set_via("one", 0, Some("gateway"));
    let id2 = receipts.issue("two", 0, None, false, None, Some("shared-rid"));
    receipts.set_via("two", 0, Some("g2"));
    let client = http::client().unwrap();
    let (trace, _) = check(
        &loaded,
        &receipts,
        &bed,
        &client,
        &[("gateway", &[]), ("g2", &[])],
    )
    .await;
    let trace = trace.unwrap();
    assert_eq!(
        trace.explained_locally,
        BTreeSet::from([format!("gateway:{id1}"), format!("g2:{id2}")]),
        "shared rid on independent gateways must attribute both local decisions: {trace:?}"
    );
    assert!(trace.explained_ambiguous.is_empty(), "{trace:?}");
}

#[tokio::test]
async fn explain_lookup_failure_still_checks_and_merges_later_gateways() {
    use std::path::PathBuf;

    use crate::bed::tests::{add_gateway, bed_of, gateway_of, hanging_up};

    let failing = hanging_up(
        "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
    );
    let miss = writing(|_| {
        let body = r#"{"error":"missing","code":"DECISION_NOT_KEPT"}"#;
        format!(
            "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed) = failing;
    add_gateway(&mut bed, "g2", &miss, "http://127.0.0.1:7101/metrics");
    let loaded = Loaded {
        name: "controller/explain-error-keeps-later-gateways".to_string(),
        dir: PathBuf::new(),
        cell: cell::parse(
            "
shows: Explain failure on gateway still checks and merges g2.
controller: { replicas: [c1] }
gateways: [gateway, g2]
workers: [{ name: a }]
script:
  - send: { as: one, via: gateway }
  - send: { as: two, via: g2 }
expect:
  - answers: { of: one, status: 200 }
  - answers: { of: two, status: 200 }
",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let mut receipts = Receipts::default();
    receipts.issue("one", 0, None, false, None, None);
    receipts.set_via("one", 0, Some("gateway"));
    receipts.issue("two", 0, None, false, None, None);
    receipts.set_via("two", 0, Some("g2"));

    let g1_page = metrics::parse("smg_worker_selection_total{policy=\"controller\"} 1\n");
    let g2_page = metrics::parse("smg_policy_placed_without_controller_total{reason=\"late\"} 1\n");
    let client = http::client().unwrap();
    let (trace, findings) = check(
        &loaded,
        &receipts,
        &bed,
        &client,
        &[("gateway", g1_page.as_slice()), ("g2", g2_page.as_slice())],
    )
    .await;
    let trace = trace.unwrap();
    assert_eq!(
        trace.placed_locally(),
        1,
        "later gateway fallback count must still be merged into trace: {trace:?}"
    );
    assert!(
        findings
            .iter()
            .any(|finding| finding.contains("`gateway`") && finding.contains("500")),
        "expected gateway explain failure in findings: {findings:?}"
    );
    assert!(
        findings
            .iter()
            .any(|finding| finding.contains("`g2`") && finding.contains("without its controller")),
        "expected g2 fallback finding even after gateway explain failure: {findings:?}"
    );

    // A missing gateway URL on the first entry must still check and merge `g2`.
    let (missing_trace, missing_findings) = check(
        &loaded,
        &receipts,
        &bed,
        &client,
        &[("gone", g1_page.as_slice()), ("g2", g2_page.as_slice())],
    )
    .await;
    assert_eq!(missing_trace.unwrap().placed_locally(), 1);
    assert!(
        missing_findings
            .iter()
            .any(|finding| finding.contains("`gone`") && finding.contains("could not find gateway")),
        "{missing_findings:?}"
    );
    assert!(
        missing_findings
            .iter()
            .any(|finding| finding.contains("`g2`") && finding.contains("without its controller")),
        "{missing_findings:?}"
    );
}

#[tokio::test]
async fn multi_gateway_explain_hits_preserve_gateway_identity_for_reused_request_id() {
    use std::path::PathBuf;

    use crate::bed::tests::{add_gateway, bed_of, gateway_of};

    let responder = |hit: bool| {
        writing(move |_| {
            if hit {
                let body = r#"{"outcome":"pick"}"#;
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                )
            } else {
                let body = r#"{"error":"missing","code":"DECISION_NOT_KEPT"}"#;
                format!(
                    "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                )
            }
        })
    };
    let loaded = Loaded {
        name: "controller/reused-id-across-gateways".to_string(),
        dir: PathBuf::new(),
        cell: cell::parse(
            "
shows: Reused x-request-id across gateways preserves which gateway hit.
gateways: [gateway, g2]
workers: [{ name: a }]
script:
  - send: { as: one, via: gateway, headers: { x-request-id: dup } }
  - send: { as: two, via: g2, headers: { x-request-id: dup } }
expect:
  - answers: { of: one, status: 200 }
  - answers: { of: two, status: 200 }
",
        )
        .unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let mut receipts = Receipts::default();
    receipts.issue("one", 0, None, false, Some("dup"), None);
    receipts.set_via("one", 0, Some("gateway"));
    receipts.issue("two", 0, None, false, Some("dup"), None);
    receipts.set_via("two", 0, Some("g2"));
    let client = http::client().unwrap();

    let run_case = |g1_hit: bool, g2_hit: bool| {
        let loaded = &loaded;
        let receipts = &receipts;
        let client = &client;
        async move {
            let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
            *gateway_of(&mut bed) = responder(g1_hit);
            add_gateway(
                &mut bed,
                "g2",
                &responder(g2_hit),
                "http://127.0.0.1:7101/metrics",
            );
            check(
                loaded,
                receipts,
                &bed,
                client,
                &[("gateway", &[]), ("g2", &[])],
            )
            .await
            .0
            .unwrap()
        }
    };

    let only_g1 = run_case(true, false).await;
    let only_g2 = run_case(false, true).await;
    let both = run_case(true, true).await;

    assert_eq!(
        only_g1.explained_locally,
        BTreeSet::from(["gateway:dup".to_string()]),
        "{only_g1:?}"
    );
    assert_eq!(
        only_g2.explained_locally,
        BTreeSet::from(["g2:dup".to_string()]),
        "{only_g2:?}"
    );
    assert_eq!(
        both.explained_locally,
        BTreeSet::from(["gateway:dup".to_string(), "g2:dup".to_string()]),
        "{both:?}"
    );
}

/// The findings of decision origin for a one-gateway controller cell whose
/// `expect` holds `entries` beside its answers, on the gateway's `page`.
async fn origin_findings(entries: &str, page: &str) -> Vec<String> {
    use crate::bed::tests::bed_of;

    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let text = format!(
        "shows: A cell.\ncontroller: {{ replicas: [c1] }}\nworkers: [{{ name: a }}]\n\
         script: [{{ send: {{ as: one }} }}]\nexpect:\n  - answers: {{ of: one, status: 200 }}\n\
         {entries}"
    );
    let loaded = Loaded {
        name: "controller/stated".to_string(),
        dir: Default::default(),
        cell: cell::parse(&text).unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let page = metrics::parse(page);
    let client = http::client().unwrap();
    let pages = [("gateway", page.as_slice())];
    check(&loaded, &Receipts::default(), &bed, &client, &pages)
        .await
        .1
}

#[tokio::test]
async fn a_count_the_cell_states_is_its_own_and_every_other_row_is_a_finding() {
    let page = "smg_policy_placed_without_controller_total{reason=\"no-session\"} 4\n\
                smg_policy_placed_without_controller_total{reason=\"late\"} 1\n\
                smg_policy_sheds_total{reason=\"flow-limit\",name=\"admission-limit\"} 3\n";
    let no_session = "  - metric: { name: smg_policy_placed_without_controller_total, \
                      labels: { reason: no-session }, is: 4 }\n";
    let sheds = "  - metric: { name: smg_policy_sheds_total, \
                 labels: { reason: flow-limit, name: admission-limit }, is: 3 }\n";

    // One reason stated: the other reason and the refusals are still findings.
    let findings = origin_findings(no_session, page).await;
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("placed 1 request(s) without its controller")
            && findings[0].contains("late=1")
            && !findings[0].contains("no-session"),
        "{findings:?}"
    );
    assert!(
        findings[1].contains("refused 3 request(s) without its controller"),
        "{findings:?}"
    );

    // An entry of no label states every reason, and the refusals are stated beside it.
    let every = "  - metric: { name: smg_policy_placed_without_controller_total, is: 5 }\n";
    let findings = origin_findings(&format!("{every}{sheds}"), page).await;
    assert!(findings.is_empty(), "{findings:?}");

    // An entry of another label value, or of another gateway's page, states nothing here.
    let other = "  - metric: { name: smg_policy_placed_without_controller_total, \
                 labels: { reason: busy }, min: 1 }\n\
                 \x20 - metric: { of: c1, name: smg_policy_sheds_total, is: 3 }\n";
    let findings = origin_findings(other, page).await;
    assert_eq!(findings.len(), 2, "{findings:?}");
    assert!(
        findings[0].contains("placed 5 request(s) without its controller"),
        "{findings:?}"
    );
}
