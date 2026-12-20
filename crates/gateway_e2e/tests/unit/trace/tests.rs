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

#[tokio::test]
async fn spec_explain_sample_and_local_fallback_expectation_detection() {
    use std::path::PathBuf;

    use crate::bed::tests::{bed_of, gateway_of};

    assert_eq!(spec_explain_sample(b"apiVersion: smg.policy/v1\n"), None);
    assert_eq!(spec_explain_sample(b"explain: { sample: 0 }\n"), None);
    assert_eq!(spec_explain_sample(b"explain: { sample: 1 }\n"), Some(1));
    assert_eq!(spec_explain_sample(b"explain: { sample: 4 }\n"), Some(4));

    let run_rule = |rule: &'static str| async move {
        let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
        *gateway_of(&mut bed) = writing(|_| {
            let body = r#"{"outcome":"pick"}"#;
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        });
        let text = format!(
            "shows: Explain rule check.\ncontroller: {{ replicas: [c1] }}\nworkers: [{{ name: a }}]\n\
             script: [{{ send: {{ as: one }} }}]\n\
             expect:\n  - answers: {{ of: one, status: 200 }}\n  \
             - metric: {{ name: {PLACED_WITHOUT_CONTROLLER}, {rule} }}\n"
        );
        let loaded = Loaded {
            name: "controller/explain-rule".to_string(),
            dir: PathBuf::new(),
            cell: cell::parse(&text).unwrap(),
            spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
            specs: BTreeMap::new(),
        };
        let mut receipts = Receipts::default();
        receipts.issue("one", 0, None, false, None, None);
        let client = http::client().unwrap();
        check(
            &loaded,
            &receipts,
            &bed,
            &client,
            &[("gateway", &[])],
            &BTreeMap::new(),
        )
        .await
        .1
    };

    assert!(
        run_rule("is: 0")
            .await
            .iter()
            .any(|f| f.contains("1 local decision(s)")),
        "is: 0 must not exempt explain hits"
    );
    assert!(
        run_rule("max: 2")
            .await
            .iter()
            .any(|f| f.contains("1 local decision(s)")),
        "max-only must not exempt explain hits"
    );
    assert!(run_rule("min: 1").await.is_empty());
    assert!(run_rule("is: 1").await.is_empty());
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
        &BTreeMap::new(),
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
    let run_two = |metric_line: &'static str| async move {
        use crate::bed::tests::gateway_of;

        let ok_200 = || {
            writing(|_| {
                let body = r#"{"outcome":"pick"}"#;
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                )
            })
        };
        let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
        *gateway_of(&mut bed) = ok_200();
        add_gateway(&mut bed, "g2", &ok_200(), "http://127.0.0.1:1/metrics");
        let text = format!(
            "shows: Multi-gateway explain exemption.\ncontroller: {{ replicas: [c1] }}\n\
             gateways: [gateway, g2]\nworkers: [{{ name: a }}]\n\
             script:\n  - send: {{ as: one, via: gateway }}\n  - send: {{ as: two, via: g2 }}\n\
             expect:\n  - answers: {{ of: one, status: 200 }}\n  - answers: {{ of: two, status: 200 }}\n  \
             - metric: {{ name: {PLACED_WITHOUT_CONTROLLER}, {metric_line} }}\n"
        );
        let loaded = Loaded {
            name: "controller/two-gateway-explain".to_string(),
            dir: PathBuf::new(),
            cell: cell::parse(&text).unwrap(),
            spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
            specs: BTreeMap::new(),
        };
        let mut receipts = Receipts::default();
        receipts.issue("one", 0, None, false, None, None);
        receipts.set_via("one", 0, Some("gateway"));
        receipts.issue("two", 0, None, false, None, None);
        receipts.set_via("two", 0, Some("g2"));
        let client = http::client().unwrap();
        check(
            &loaded,
            &receipts,
            &bed,
            &client,
            &[("gateway", &[]), ("g2", &[])],
            &BTreeMap::new(),
        )
        .await
        .1
    };
    assert!(run_two("of: each, min: 1").await.is_empty());
    let omitted_findings = run_two("min: 1").await;
    assert_eq!(omitted_findings.len(), 1, "{omitted_findings:?}");
    assert!(
        omitted_findings[0].contains("`g2`") && !omitted_findings[0].contains("`gateway`"),
        "{omitted_findings:?}"
    );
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
        &BTreeMap::new(),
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
        &BTreeMap::new(),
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

    let (missing_trace, missing_findings) = check(
        &loaded,
        &receipts,
        &bed,
        &client,
        &[("gone", g1_page.as_slice()), ("g2", g2_page.as_slice())],
        &BTreeMap::new(),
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
                &BTreeMap::new(),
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
    check(
        &loaded,
        &Receipts::default(),
        &bed,
        &client,
        &pages,
        &BTreeMap::new(),
    )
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

    let every = "  - metric: { name: smg_policy_placed_without_controller_total, is: 5 }\n";
    let findings = origin_findings(&format!("{every}{sheds}"), page).await;
    assert!(findings.is_empty(), "{findings:?}");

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

#[tokio::test]
async fn positive_rose_exempts_local_explain_and_zero_rose_does_not() {
    use std::path::PathBuf;

    use crate::bed::tests::{bed_of, gateway_of};

    let run_rule = |rule: &'static str| async move {
        let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
        *gateway_of(&mut bed) = writing(|_| {
            let body = r#"{"outcome":"pick"}"#;
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        });
        let text = format!(
            "shows: Rose explain check.\ncontroller: {{ replicas: [c1] }}\nworkers: [{{ name: a }}]\n\
             script: [{{ mark: start }}, {{ send: {{ as: one }} }}]\n\
             expect:\n  - answers: {{ of: one, status: 200 }}\n  \
             - metric: {{ name: {PLACED_WITHOUT_CONTROLLER}, {rule} }}\n"
        );
        let loaded = Loaded {
            name: "controller/rose-explain".to_string(),
            dir: PathBuf::new(),
            cell: cell::parse(&text).unwrap(),
            spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
            specs: BTreeMap::new(),
        };
        let mut receipts = Receipts::default();
        receipts.issue("one", 0, None, false, None, None);
        let marks = BTreeMap::from([(
            "start".to_string(),
            BTreeMap::from([("gateway".to_string(), Vec::new())]),
        )]);
        let client = http::client().unwrap();
        check(
            &loaded,
            &receipts,
            &bed,
            &client,
            &[("gateway", &[])],
            &marks,
        )
        .await
        .1
    };

    assert!(run_rule("since: start, rose: 1").await.is_empty());
    assert!(run_rule("since: start, rose: { min: 1 }").await.is_empty());
    assert!(run_rule("since: start, rose: 0")
        .await
        .iter()
        .any(|f| f.contains("1 local decision(s)")));
    assert!(run_rule("since: start, rose: { min: 0, max: 2 }")
        .await
        .iter()
        .any(|f| f.contains("1 local decision(s)")));
}

#[tokio::test]
async fn windowed_metric_expectation_does_not_exempt_fallbacks_outside_its_interval() {
    use crate::bed::tests::bed_of;

    let bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    let text = format!(
        "shows: Windowed fallback check.\ncontroller: {{ replicas: [c1] }}\nworkers: [{{ name: a }}]\n\
         script:\n  - mark: m1\n  - send: {{ as: one }}\n  - mark: m2\n  - send: {{ as: two }}\n\
         expect:\n  - answers: {{ of: one, status: 200 }}\n  - answers: {{ of: two, status: 200 }}\n\
         \x20 - metric: {{ name: {PLACED_WITHOUT_CONTROLLER}, labels: {{ reason: late }}, since: m1, until: m2, rose: 0 }}\n"
    );
    let loaded = Loaded {
        name: "controller/windowed-fallback".to_string(),
        dir: Default::default(),
        cell: cell::parse(&text).unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let page = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 1\n"
    ));
    let client = http::client().unwrap();
    let (_, findings) = check(
        &loaded,
        &Receipts::default(),
        &bed,
        &client,
        &[("gateway", page.as_slice())],
        &BTreeMap::new(),
    )
    .await;
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(
        findings[0].contains("placed 1 request(s) without its controller")
            && findings[0].contains("late=1"),
        "{findings:?}"
    );

    // With mark scrapes: m1=0, m2=0, final=1 -> still catches fallback after m2.
    let marks_zero = BTreeMap::from([
        (
            "m1".to_string(),
            BTreeMap::from([("gateway".to_string(), Vec::new())]),
        ),
        (
            "m2".to_string(),
            BTreeMap::from([("gateway".to_string(), Vec::new())]),
        ),
    ]);
    let (_, after_m2) = check(
        &loaded,
        &Receipts::default(),
        &bed,
        &client,
        &[("gateway", page.as_slice())],
        &marks_zero,
    )
    .await;
    assert_eq!(after_m2.len(), 1, "{after_m2:?}");
    assert!(
        after_m2[0].contains("placed 1 request(s) without its controller"),
        "{after_m2:?}"
    );

    // Interval covers [m1, m2] where count rose from 0 to 2, and final is 2 -> no finding.
    let cover_text = format!(
        "shows: Covered rise passes.\ncontroller: {{ replicas: [c1] }}\nworkers: [{{ name: a }}]\n\
         script:\n  - mark: m1\n  - send: {{ as: one }}\n  - mark: m2\n  - send: {{ as: two }}\n\
         expect:\n  - answers: {{ of: one, status: 200 }}\n  - answers: {{ of: two, status: 200 }}\n\
         \x20 - metric: {{ name: {PLACED_WITHOUT_CONTROLLER}, labels: {{ reason: late }}, since: m1, until: m2, rose: 2 }}\n\
         \x20 - metric: {{ name: {SHEDS}, labels: {{ reason: flow-limit, name: gate }}, since: m1, until: m2, rose: 0 }}\n"
    );
    let covered_cell = Loaded {
        name: "controller/windowed-covered".to_string(),
        dir: Default::default(),
        cell: cell::parse(&cover_text).unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let m1_page = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 0\n"
    ));
    let m2_page = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 2\n"
    ));
    let marks_covered = BTreeMap::from([
        (
            "m1".to_string(),
            BTreeMap::from([("gateway".to_string(), m1_page)]),
        ),
        (
            "m2".to_string(),
            BTreeMap::from([("gateway".to_string(), m2_page.clone())]),
        ),
    ]);
    let (_, none) = check(
        &covered_cell,
        &Receipts::default(),
        &bed,
        &client,
        &[("gateway", m2_page.as_slice())],
        &marks_covered,
    )
    .await;
    assert!(none.is_empty(), "{none:?}");

    // Fallback before m1 (+1) and after m2 (+1) plus a shed after m2 (+1) are all caught.
    let m1_pre = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 1\n"
    ));
    let m2_mid = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 3\n"
    ));
    let end_extra = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 4\n\
         {SHEDS}{{reason=\"flow-limit\",name=\"gate\"}} 1\n"
    ));
    let marks_extra = BTreeMap::from([
        (
            "m1".to_string(),
            BTreeMap::from([("gateway".to_string(), m1_pre)]),
        ),
        (
            "m2".to_string(),
            BTreeMap::from([("gateway".to_string(), m2_mid)]),
        ),
    ]);
    let (_, extra) = check(
        &covered_cell,
        &Receipts::default(),
        &bed,
        &client,
        &[("gateway", end_extra.as_slice())],
        &marks_extra,
    )
    .await;
    assert_eq!(extra.len(), 2, "{extra:?}");
    assert!(
        extra[0].contains("placed 2 request(s) without its controller")
            && extra[0].contains("late=2"),
        "{extra:?}"
    );
    assert!(
        extra[1].contains("refused 1 request(s) without its controller")
            && extra[1].contains("flow-limit/gate=1"),
        "{extra:?}"
    );
}

#[tokio::test]
async fn positive_rose_keeps_ambiguous_explain_hits_and_outside_window_local_decisions() {
    use std::path::PathBuf;

    use crate::bed::tests::{bed_of, gateway_of};

    let explain_200 = || {
        writing(|_| {
            let body = r#"{"outcome":"pick"}"#;
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                 connection: close\r\n\r\n{body}",
                body.len()
            )
        })
    };
    let text = format!(
        "shows: Windowed positive rose keeps ambiguous and outside-window explain hits.\n\
         controller: {{ replicas: [c1] }}\nworkers: [{{ name: a }}]\n\
         script:\n  - send: {{ as: before }}\n  - mark: m1\n  - send: {{ as: inside }}\n  \
         - mark: m2\n  - send: {{ as: after }}\n\
         expect:\n  - answers: {{ of: before, status: 200 }}\n  - answers: {{ of: inside, status: 200 }}\n  \
         - answers: {{ of: after, status: 200 }}\n  \
         - metric: {{ name: {PLACED_WITHOUT_CONTROLLER}, labels: {{ reason: late }}, since: m1, until: m2, rose: 1 }}\n"
    );
    let loaded = Loaded {
        name: "controller/windowed-explain".to_string(),
        dir: PathBuf::new(),
        cell: cell::parse(&text).unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let m1_page = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 0\n"
    ));
    let m2_page = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 1\n"
    ));
    let marks = BTreeMap::from([
        (
            "m1".to_string(),
            BTreeMap::from([("gateway".to_string(), m1_page)]),
        ),
        (
            "m2".to_string(),
            BTreeMap::from([("gateway".to_string(), m2_page.clone())]),
        ),
    ]);
    let client = http::client().unwrap();

    // Shared ID across `inside` and `after` stays ambiguous and must fail even with positive rose.
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed) = explain_200();
    let mut shared = Receipts::default();
    shared.issue("inside", 0, None, false, None, None);
    shared.rebind("inside", 0, "shared");
    shared.issue("after", 0, None, false, None, None);
    shared.rebind("after", 0, "shared");
    let (_, amb_findings) = check(
        &loaded,
        &shared,
        &bed,
        &client,
        &[("gateway", m2_page.as_slice())],
        &marks,
    )
    .await;
    assert!(
        amb_findings
            .iter()
            .any(|f| f.contains("shared lookup key(s)") && f.contains("`shared`")),
        "{amb_findings:?}"
    );

    // Distinct IDs: `inside` is exempted by [m1, m2], while `before` and `after` must still fail.
    let mut bed2 = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed2) = explain_200();
    let mut distinct = Receipts::default();
    let before_id = distinct.issue("before", 0, None, false, None, None);
    let inside_id = distinct.issue("inside", 0, None, false, None, None);
    distinct.issue("after", 0, None, false, None, None);
    let (_, out_findings) = check(
        &loaded,
        &distinct,
        &bed2,
        &client,
        &[("gateway", m2_page.as_slice())],
        &marks,
    )
    .await;
    assert_eq!(out_findings.len(), 1, "{out_findings:?}");
    assert!(
        out_findings[0].contains("2 local decision(s)")
            && out_findings[0].contains(&before_id)
            && !out_findings[0].contains(&inside_id),
        "{out_findings:?}"
    );
}

#[tokio::test]
async fn reused_request_id_across_gateways_uses_that_gateways_send_for_window_exemption() {
    use std::path::PathBuf;

    use crate::bed::tests::{add_gateway, bed_of, gateway_of};

    let explain_404 = writing(|_| {
        let body = r#"{"error":"not kept","code":"DECISION_NOT_KEPT"}"#;
        format!(
            "HTTP/1.1 404 Not Found\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let explain_200 = writing(|_| {
        let body = r#"{"outcome":"pick"}"#;
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{body}",
            body.len()
        )
    });
    let text = format!(
        "shows: Reused explicit request id across gateways resolves each gateway's own send.\n\
         controller: {{ replicas: [c1] }}\ngateways: [gateway, g2]\nworkers: [{{ name: a }}]\n\
         script:\n  - send: {{ as: on_g1, via: gateway, headers: {{ x-request-id: dup }} }}\n  \
         - mark: m1\n  - send: {{ as: on_g2, via: g2, headers: {{ x-request-id: dup }} }}\n\
         expect:\n  - answers: {{ of: on_g1, status: 200 }}\n  - answers: {{ of: on_g2, status: 200 }}\n  \
         - metric: {{ of: g2, name: {PLACED_WITHOUT_CONTROLLER}, labels: {{ reason: late }}, since: m1, rose: 1 }}\n"
    );
    let loaded = Loaded {
        name: "controller/reused-id-window".to_string(),
        dir: PathBuf::new(),
        cell: cell::parse(&text).unwrap(),
        spec_text: b"apiVersion: smg.policy/v1\nexplain: { sample: 1 }\n".to_vec(),
        specs: BTreeMap::new(),
    };
    let mut bed = bed_of(&[("a", "http://127.0.0.1:7001")]);
    *gateway_of(&mut bed) = explain_404;
    add_gateway(&mut bed, "g2", &explain_200, "http://127.0.0.1:1/metrics");

    let mut receipts = Receipts::default();
    receipts.issue("on_g1", 0, None, false, Some("dup"), None);
    receipts.set_via("on_g1", 0, Some("gateway"));
    receipts.issue("on_g2", 0, None, false, Some("dup"), None);
    receipts.set_via("on_g2", 0, Some("g2"));

    let g2_end = metrics::parse(&format!(
        "{PLACED_WITHOUT_CONTROLLER}{{reason=\"late\"}} 1\n"
    ));
    let marks = BTreeMap::from([(
        "m1".to_string(),
        BTreeMap::from([("g2".to_string(), Vec::new())]),
    )]);
    let client = http::client().unwrap();
    let (trace, findings) = check(
        &loaded,
        &receipts,
        &bed,
        &client,
        &[("gateway", &[]), ("g2", g2_end.as_slice())],
        &marks,
    )
    .await;
    assert!(
        trace.unwrap().explained_locally.contains("g2:dup"),
        "expected g2 local explain hit to be recorded"
    );
    assert!(findings.is_empty(), "{findings:?}");
}
