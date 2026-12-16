use super::*;

fn receipt(
    worker: &str,
    seq: u64,
    arrived_unix_ns: u64,
    request_id: &str,
    x_request_id: Option<&str>,
) -> Receipt {
    Receipt {
        worker: worker.to_string(),
        role: None,
        seq,
        arrived_unix_ns,
        request_id: request_id.to_string(),
        x_request_id: x_request_id.map(str::to_string),
    }
}

#[test]
fn issued_ids_are_unique_header_safe_and_preserve_explicit_values() {
    let mut receipts = Receipts::default();
    let a = receipts.issue("burst", 0, None, false, None, None);
    let b = receipts.issue("burst", 1, None, false, None, None);
    let spaces = receipts.issue("has spaces / weird!", 0, None, false, None, None);
    let explicit = receipts.issue("named", 0, None, false, Some("talk-1"), None);
    assert_ne!(a, b);
    assert_eq!(explicit, "talk-1");
    for id in [&a, &b, &spaces, &explicit] {
        assert!(!id.is_empty() && id.len() <= 128, "{id}");
        assert!(
            id.bytes().all(|byte| (b'!'..=b'~').contains(&byte)),
            "{id:?}"
        );
    }
    receipts.rebind("named", 0, "minted-1");
    assert_eq!(receipts.sent[3].id, "talk-1");
    assert_eq!(receipts.sent[3].echoed_id.as_deref(), Some("minted-1"));
    assert_eq!(receipts.sent[3].effective_id(), "minted-1");
}

#[test]
fn ingest_matches_http_headers_grpc_suffixes_retries_and_unmatched() {
    let mut receipts = Receipts::default();
    let http_id = receipts.issue("http", 0, None, false, None, None);
    let grpc_id = receipts.issue("grpc", 0, None, false, None, None);
    let pair_id = receipts.issue("pair", 0, None, false, None, None);
    let encode_id = receipts.issue("enc", 0, None, false, None, None);
    let batch_id = receipts.issue("batch", 0, None, false, None, None);
    let rid_id = receipts.issue("with-rid", 0, None, false, None, Some("talk-99"));
    let user_dash_zero = receipts.issue("literal", 0, None, false, Some("req-0"), None);
    let direct_id = receipts.issue("direct", 0, Some("a"), true, None, None);

    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    receipts.ingest([
        // Retry of http_id: arrives at b after a, fed out of order to check sorting.
        receipt("b", 1, 200, "", Some(&http_id)),
        receipt("a", 1, 100, "", Some(&http_id)),
        // Regular gRPC with -{uuid}.
        receipt("a", 2, 300, &format!("{grpc_id}-{u1}"), None),
        // Disaggregated pair and fan-out sub-request suffixes.
        receipt("p", 1, 400, &format!("{pair_id}-{u1}-prefill"), None),
        receipt("d", 1, 500, &format!("{pair_id}-{u1}-0"), None),
        // Encode push handoff suffix.
        receipt("e", 1, 600, &format!("{encode_id}-{u1}-encode-{u2}"), None),
        // Batch completion sub-request.
        receipt("a", 3, 700, &format!("{batch_id}-p0-{u1}"), None),
        // gRPC request keyed by body `rid`.
        receipt("a", 4, 800, "talk-99", None),
        // Literal ID ending in `-0` must match itself, not strip `-0`.
        receipt("a", 5, 900, &format!("{user_dash_zero}-{u1}"), None),
        // Direct-to-worker request.
        receipt("a", 6, 950, "", Some(&direct_id)),
        // Unknown receipt goes to `unmatched`.
        receipt("b", 2, 999, "stray-id", None),
    ]);

    assert_eq!(receipts.workers_of(&http_id), ["a", "b"]);
    assert_eq!(receipts.attempts(&http_id), 2);
    assert_eq!(receipts.workers_of(&grpc_id), ["a"]);
    assert_eq!(receipts.workers_of(&pair_id), ["p", "d"]);
    assert_eq!(receipts.workers_of(&encode_id), ["e"]);
    assert_eq!(receipts.workers_of(&batch_id), ["a"]);
    assert_eq!(receipts.workers_of(&rid_id), ["a"]);
    assert_eq!(receipts.workers_of(&user_dash_zero), ["a"]);
    assert_eq!(receipts.workers_of(&direct_id), ["a"]);
    assert_eq!(receipts.unmatched.len(), 1);
    assert_eq!(receipts.unmatched[0].request_id, "stray-id");
    assert_eq!(receipts.total_received(), 11);
    assert_eq!(receipts.gateway_sent().count(), 7);
    let http_send: Vec<_> = receipts.of_send("http").collect();
    assert_eq!(http_send.len(), 1);
    assert_eq!(http_send[0].1.len(), 2);
}

#[test]
fn generated_ids_skip_explicit_ids_issued_earlier() {
    let mut receipts = Receipts::default();
    let explicit = receipts.issue("first", 0, None, false, Some("e2e-2-second"), None);
    let generated = receipts.issue("second", 0, None, false, None, None);
    assert_eq!(explicit, "e2e-2-second");
    assert_ne!(generated, explicit);
}

#[test]
fn rebind_keeps_sent_id_stable_and_matches_both_http_and_grpc_receipts() {
    let mut receipts = Receipts::default();
    let http_injected = receipts.issue("http-one", 0, None, false, None, None);
    let grpc_injected = receipts.issue("grpc-one", 0, None, false, None, None);
    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    receipts.rebind("http-one", 0, "chatcmpl-http");
    receipts.rebind("grpc-one", 0, "chatcmpl-grpc");
    receipts.ingest([
        receipt("a", 1, 100, "", Some(&http_injected)),
        receipt("b", 1, 200, &format!("chatcmpl-grpc-{u1}"), None),
    ]);
    assert_eq!(receipts.workers_of(&http_injected), ["a"]);
    assert_eq!(receipts.workers_of(&grpc_injected), ["b"]);
    assert!(receipts.unmatched.is_empty(), "{:?}", receipts.unmatched);
    assert!(receipts.ambiguity(&http_injected).is_none());
    assert!(receipts.ambiguity(&grpc_injected).is_none());
}

#[test]
fn literal_id_does_not_capture_another_requests_grpc_batch_receipt() {
    let mut receipts = Receipts::default();
    let batch_id = receipts.issue("batch", 0, None, false, Some("job"), None);
    let literal_id = receipts.issue("other", 0, None, false, Some("job-p0"), None);
    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    receipts.ingest([receipt("a", 1, 100, &format!("job-p0-{u1}"), None)]);
    assert_eq!(
        receipts.attempts(&literal_id),
        0,
        "literal `job-p0` must not capture `job`'s batch receipt"
    );
    assert_eq!(receipts.attempts(&batch_id), 0);
    assert_eq!(receipts.unmatched.len(), 1);
    assert!(receipts.ambiguity(&literal_id).is_some());
    assert!(receipts.ambiguity(&batch_id).is_some());
}

#[test]
fn shared_echoed_id_leaves_grpc_receipts_unmatched_and_marks_both_ambiguous() {
    let mut receipts = Receipts::default();
    let id_a = receipts.issue("burst", 0, None, false, None, None);
    let id_b = receipts.issue("burst", 1, None, false, None, None);
    receipts.rebind("burst", 0, "shared");
    receipts.rebind("burst", 1, "shared");
    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    receipts.ingest([
        receipt("a", 1, 100, &format!("shared-{u1}"), None),
        receipt("b", 1, 200, &format!("shared-{u2}"), None),
    ]);
    assert_eq!(receipts.attempts(&id_a), 0);
    assert_eq!(receipts.attempts(&id_b), 0);
    assert_eq!(receipts.unmatched.len(), 2);
    assert!(receipts.ambiguity(&id_a).is_some());
    assert!(receipts.ambiguity(&id_b).is_some());
}
