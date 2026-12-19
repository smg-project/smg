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

#[test]
fn checked_request_does_not_capture_open_requests_grpc_receipt_after_rebind() {
    let mut receipts = Receipts::default();
    let _open_id = receipts.issue("open", 0, None, true, None, None);
    let checked_id = receipts.issue("checked", 0, None, false, Some("alpha"), None);
    receipts.rebind("checked", 0, "beta");
    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    receipts.ingest([
        receipt("a", 1, 100, &format!("alpha-{u1}"), None),
        receipt("b", 1, 200, &format!("beta-{u2}"), None),
    ]);
    assert_eq!(receipts.attempts(&checked_id), 1);
    assert_eq!(receipts.workers_of(&checked_id), ["b"]);
}

#[test]
fn shared_grpc_rid_ingests_linearly_with_bounded_ambiguity_notes() {
    let count = 4096;
    let mut receipts = Receipts::default();
    let mut ids = Vec::with_capacity(count);
    for n in 0..count {
        ids.push(receipts.issue("burst", n as u32, None, false, None, Some("shared")));
    }
    let incoming: Vec<_> = (0..count)
        .map(|n| receipt("a", n as u64 + 1, (n as u64 + 1) * 10, "shared", None))
        .collect();
    receipts.ingest(incoming);
    assert_eq!(receipts.unmatched.len(), count);
    let total_note_bytes: usize = receipts.ambiguous.values().map(String::len).sum();
    assert!(
        total_note_bytes < 512,
        "expected bounded ambiguity diagnostics, got {total_note_bytes} bytes across {} entries",
        receipts.ambiguous.len()
    );
    assert!(receipts.ambiguity(&ids[0]).is_some());
    assert!(receipts.ambiguity(&ids[count - 1]).is_some());
}

#[test]
fn of_send_keeps_uniquely_resolved_receipts_separate_when_sent_ids_repeat() {
    let mut receipts = Receipts::default();
    receipts.issue("first", 0, None, false, Some("dup"), None);
    receipts.issue("second", 0, None, false, Some("dup"), None);
    receipts.rebind("first", 0, "c1");
    receipts.rebind("second", 0, "c2");
    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    receipts.ingest([
        receipt("a", 1, 100, &format!("c1-{u1}"), None),
        receipt("b", 1, 200, &format!("c2-{u2}"), None),
    ]);
    let first: Vec<_> = receipts.of_send("first").collect();
    let second: Vec<_> = receipts.of_send("second").collect();
    assert_eq!(first.len(), 1);
    assert_eq!(second.len(), 1);
    assert_eq!(first[0].1.len(), 1, "first={:?}", first[0].1);
    assert_eq!(second[0].1.len(), 1, "second={:?}", second[0].1);
    assert_eq!(first[0].1[0].worker, "a");
    assert_eq!(second[0].1[0].worker, "b");
}

#[test]
fn synthetic_duplicate_bucket_key_does_not_shadow_literal_request_id() {
    let mut receipts = Receipts::default();
    receipts.issue("burst", 0, None, false, Some("burst#0"), Some("r-0"));
    receipts.issue("burst", 1, None, false, Some("burst#0"), Some("r-1"));
    let refused = receipts.issue("refused", 0, None, false, Some("burst#0@0"), None);
    receipts.ingest([
        receipt("a", 1, 100, "r-0", None),
        receipt("b", 1, 200, "r-1", None),
    ]);
    assert_eq!(
        receipts.attempts(&refused),
        0,
        "synthetic bucket key must not credit another request's receipt to literal `{refused}`"
    );
    assert!(receipts.of(&refused).is_empty());
    assert!(receipts.ambiguity(&refused).is_none());
    assert_eq!(receipts.total_received(), 2);
}

#[test]
fn unrelated_duplicate_header_does_not_invalidate_uniquely_matched_http_receipt() {
    let mut receipts = Receipts::default();
    receipts.issue("dup", 0, None, false, Some("shared"), None);
    receipts.issue("dup", 1, None, false, Some("shared"), None);
    let checked = receipts.issue("checked", 0, None, false, None, Some("shared"));
    receipts.ingest([
        receipt("a", 1, 100, "", Some("shared")),
        receipt("a", 2, 200, "", Some("shared")),
        receipt("b", 1, 300, "", Some(&checked)),
    ]);
    assert_eq!(receipts.attempts(&checked), 1);
    assert_eq!(receipts.workers_of(&checked), ["b"]);
    assert_eq!(
        receipts.ambiguity(&checked),
        None,
        "unrelated duplicate header must not invalidate a uniquely matched HTTP receipt"
    );
    assert!(receipts.ambiguity("shared").is_some());
}

#[test]
fn deserialized_receipts_preserve_shared_grpc_wire_id_ambiguity() {
    let mut receipts = Receipts::default();
    let id_a = receipts.issue("burst", 0, None, false, None, Some("shared"));
    let id_b = receipts.issue("burst", 1, None, false, None, Some("shared"));
    let http_only = receipts.issue("other", 0, None, false, None, None);
    receipts.ingest([
        receipt("a", 1, 100, "shared", None),
        receipt("b", 1, 200, "", Some(&http_only)),
    ]);
    assert!(receipts.ambiguity(&id_a).is_some());
    assert!(receipts.ambiguity(&id_b).is_some());
    assert!(receipts.ambiguity(&http_only).is_none());

    let json = serde_json::to_string(&receipts).unwrap();
    let round_tripped: Receipts = serde_json::from_str(&json).unwrap();
    assert!(
        round_tripped.ambiguity(&id_a).is_some(),
        "deserialized Receipts must preserve shared gRPC wire-id ambiguity for `{id_a}`"
    );
    assert!(
        round_tripped.ambiguity(&id_b).is_some(),
        "deserialized Receipts must preserve shared gRPC wire-id ambiguity for `{id_b}`"
    );
    assert!(round_tripped.ambiguity(&http_only).is_none());

    // Namespace isolation must still hold after deserialization too.
    let mut isolated = Receipts::default();
    isolated.issue("dup", 0, None, false, Some("shared"), None);
    isolated.issue("dup", 1, None, false, Some("shared"), None);
    let checked = isolated.issue("checked", 0, None, false, None, Some("shared"));
    isolated.ingest([
        receipt("a", 1, 100, "", Some("shared")),
        receipt("a", 2, 200, "", Some("shared")),
        receipt("b", 1, 300, "", Some(&checked)),
    ]);
    let isolated_back: Receipts =
        serde_json::from_str(&serde_json::to_string(&isolated).unwrap()).unwrap();
    assert_eq!(isolated_back.ambiguity(&checked), None);
    assert!(isolated_back.ambiguity("shared").is_some());
}
