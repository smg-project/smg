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
        receipt("b", 1, 200, "", Some(&http_id)),
        receipt("a", 1, 100, "", Some(&http_id)),
        receipt("a", 2, 300, &format!("{grpc_id}-{u1}"), None),
        receipt("p", 1, 400, &format!("{pair_id}-{u1}-prefill"), None),
        receipt("d", 1, 500, &format!("{pair_id}-{u1}-0"), None),
        receipt("e", 1, 600, &format!("{encode_id}-{u1}-encode-{u2}"), None),
        receipt("a", 3, 700, &format!("{batch_id}-p0-{u1}"), None),
        receipt("a", 4, 800, "talk-99", None),
        // Literal ID ending in `-0` must match itself, not strip `-0`.
        receipt("a", 5, 900, &format!("{user_dash_zero}-{u1}"), None),
        receipt("a", 6, 950, "", Some(&direct_id)),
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

#[test]
fn empty_grpc_rid_is_wire_base_and_cannot_be_claimed_by_other_sends() {
    let u1 = "01945a2b-1234-7def-89ab-cdef01234567";
    let u2 = "01945a2b-1234-7def-89ab-cdef01234568";
    let u3 = "01945a2b-1234-7def-89ab-cdef01234569";
    let u4 = "01945a2b-1234-7def-89ab-cdef0123456a";
    let u5 = "01945a2b-1234-7def-89ab-cdef0123456b";

    // Row 4a/4b: empty-rid gRPC batch beside `-p0`/`-p1` header IDs and an unrelated send.
    let mut overlap = Receipts::default();
    let batch = overlap.issue("batch", 0, None, false, None, Some(""));
    let claim0 = overlap.issue("claim", 0, None, false, Some("-p0"), None);
    let claim1 = overlap.issue("claim", 1, None, false, Some("-p1"), None);
    let other = overlap.issue("other", 0, None, false, None, None);
    overlap.ingest([
        receipt("p1", 1, 100, &format!("-p0-{u1}"), None),
        receipt("d1", 1, 110, &format!("-p0-{u1}"), None),
        receipt("p2", 1, 120, &format!("-p1-{u2}"), None),
        receipt("d1", 2, 130, &format!("-p1-{u2}"), None),
        receipt("p2", 2, 140, &format!("-p0-{u3}"), None),
        receipt("d2", 1, 150, &format!("-p0-{u3}"), None),
        receipt("p1", 2, 160, &format!("-p1-{u4}"), None),
        receipt("d2", 2, 170, &format!("-p1-{u4}"), None),
        receipt("p1", 3, 180, &format!("{other}-{u5}"), None),
        receipt("d1", 3, 190, &format!("{other}-{u5}"), None),
    ]);
    assert_eq!(overlap.attempts(&claim0), 0);
    assert_eq!(overlap.attempts(&claim1), 0);
    assert_eq!(overlap.attempts(&batch), 0);
    assert!(overlap.ambiguity(&claim0).is_some());
    assert!(overlap.ambiguity(&claim1).is_some());
    assert!(overlap.ambiguity(&batch).is_some());
    assert_eq!(overlap.attempts(&other), 2);
    assert_eq!(overlap.ambiguity(&other), None);

    // Row 1: solo empty-rid gRPC requests (pair batch, pair single, regular batch).
    let mut solo = Receipts::default();
    let solo_batch = solo.issue("batch", 0, None, false, None, Some(""));
    solo.ingest([
        receipt("p1", 1, 100, &format!("-p0-{u1}"), None),
        receipt("p2", 1, 200, &format!("-p1-{u2}"), None),
        receipt("a", 1, 300, &format!("-{u3}"), None),
        receipt("b", 1, 400, "-p0", None),
    ]);
    assert_eq!(solo.workers_of(&solo_batch), ["p1", "p2", "a", "b"]);
    assert_eq!(solo.ambiguity(&solo_batch), None);
    assert!(solo.unmatched.is_empty());

    // Row 2: two requests with empty rid share wire key `""`.
    let mut shared = Receipts::default();
    let r1 = shared.issue("plain", 0, None, false, None, Some(""));
    let r2 = shared.issue("plain", 1, None, false, None, Some(""));
    let ok = shared.issue("trial", 0, None, false, None, None);
    shared.ingest([
        receipt("p1", 1, 100, &format!("-{u1}"), None),
        receipt("p2", 1, 200, &format!("-{u2}"), None),
        receipt("p1", 2, 300, &format!("{ok}-{u3}"), None),
    ]);
    assert_eq!(shared.attempts(&r1), 0);
    assert_eq!(shared.attempts(&r2), 0);
    assert!(shared.ambiguity(&r1).is_some());
    assert!(shared.ambiguity(&r2).is_some());
    assert_eq!(shared.attempts(&ok), 1);
    assert_eq!(shared.ambiguity(&ok), None);

    // HTTP with empty rid still matches by header, and empty wire ID stays unowned.
    let mut http = Receipts::default();
    let h1 = http.issue("http", 0, None, false, None, Some(""));
    let h2 = http.issue("http", 1, None, false, None, Some(""));
    let lost = http.issue("lost", 0, None, false, None, None);
    http.ingest([
        receipt("p1", 1, 100, "", Some(&h1)),
        receipt("p2", 1, 200, "", Some(&h2)),
        receipt("p1", 2, 300, "", None),
    ]);
    assert_eq!(http.attempts(&h1), 1);
    assert_eq!(http.attempts(&h2), 1);
    assert_eq!(http.ambiguity(&h1), None);
    assert_eq!(http.ambiguity(&h2), None);
    assert_eq!(http.attempts(&lost), 0);
    assert_eq!(http.unmatched.len(), 1);

    // An empty `x-request-id` without `body.rid` does not own wire key `""`.
    let mut blank = Receipts::default();
    let _empty_hdr = blank.issue("blank", 0, None, false, Some(""), None);
    let dash_p0 = blank.issue("claim", 0, None, false, Some("-p0"), None);
    blank.ingest([receipt("p1", 1, 100, &format!("-p0-{u1}"), None)]);
    assert_eq!(blank.attempts(&dash_p0), 1);
    assert_eq!(blank.ambiguity(&dash_p0), None);
}

#[test]
fn unowned_for_returns_only_ownerless_receipts_for_requests_without_their_own() {
    let mut receipts = Receipts::default();
    receipts.issue("warm", 0, None, false, Some("warm"), None);
    receipts.issue("warm", 1, None, false, Some("warm"), None);
    let matched = receipts.issue("trial", 0, None, false, None, None);
    let zero = receipts.issue("zero", 0, None, false, None, None);
    receipts.ingest([
        receipt("p1", 1, 100, "", Some("warm")),
        receipt("p2", 1, 200, "", Some("warm")),
        receipt("p1", 2, 300, "", Some(&matched)),
        receipt("p2", 2, 400, "", None),
    ]);
    assert_eq!(receipts.unmatched.len(), 3);
    assert_eq!(receipts.unowned_for(&matched).count(), 0);
    let got: Vec<&str> = receipts
        .unowned_for(&zero)
        .map(|r| r.worker.as_str())
        .collect();
    assert_eq!(got, ["p2"]);

    let round_tripped: Receipts =
        serde_json::from_str(&serde_json::to_string(&receipts).unwrap()).unwrap();
    assert_eq!(round_tripped.unowned_for(&matched).count(), 0);
    let back: Vec<&str> = round_tripped
        .unowned_for(&zero)
        .map(|r| r.worker.as_str())
        .collect();
    assert_eq!(back, ["p2"]);

    // Shared receipts alone leave `unowned_for` empty even for a zero-receipt request.
    let mut shared_only = Receipts::default();
    shared_only.issue("warm", 0, None, false, Some("warm"), None);
    shared_only.issue("warm", 1, None, false, Some("warm"), None);
    let refused = shared_only.issue("refused", 0, None, false, None, None);
    shared_only.ingest([receipt("p1", 1, 100, "", Some("warm"))]);
    assert_eq!(shared_only.unmatched.len(), 1);
    assert_eq!(shared_only.unowned_for(&refused).count(), 0);
}

#[test]
fn bare_empty_wire_id_resolves_only_for_grpc_empty_rid_owners() {
    let mut solo = Receipts {
        grpc: true,
        ..Receipts::default()
    };
    let warm = solo.issue("warm", 0, None, false, None, Some(""));
    let refused = solo.issue("refused", 0, None, false, None, None);
    solo.ingest([receipt("w1", 1, 100, "", None)]);
    assert_eq!(solo.workers_of(&warm), ["w1"]);
    assert!(solo.unmatched.is_empty());
    assert_eq!(solo.unowned_for(&refused).count(), 0);

    // Two regular gRPC requests with empty rid share `""`, leaving it ambiguous rather than unowned.
    let mut shared = Receipts {
        grpc: true,
        ..Receipts::default()
    };
    let w1 = shared.issue("warm", 0, None, false, None, Some(""));
    let w2 = shared.issue("warm", 1, None, false, None, Some(""));
    let refused = shared.issue("refused", 0, None, false, None, None);
    shared.ingest([
        receipt("w1", 1, 100, "", None),
        receipt("w1", 2, 200, "", None),
    ]);
    assert!(shared.ambiguity(&w1).is_some());
    assert!(shared.ambiguity(&w2).is_some());
    assert_eq!(shared.unowned_for(&refused).count(), 0);
    let back: Receipts = serde_json::from_str(&serde_json::to_string(&shared).unwrap()).unwrap();
    assert!(back.grpc);
    assert!(back.ambiguity(&w1).is_some());
    assert_eq!(back.unowned_for(&refused).count(), 0);

    // Without an explicit empty rid (even with empty x-request-id), bare `""` stays unowned on gRPC.
    let mut stray = Receipts {
        grpc: true,
        ..Receipts::default()
    };
    let _empty_hdr = stray.issue("blank", 0, None, false, Some(""), None);
    let refused = stray.issue("refused", 0, None, false, None, None);
    stray.ingest([receipt("w1", 1, 100, "", None)]);
    assert_eq!(stray.unowned_for(&refused).count(), 1);

    // On HTTP (`grpc: false`), missing-ID receipts stay unowned even when another send has `rid: ""`.
    let mut http = Receipts::default();
    let with_rid = http.issue("warm", 0, None, false, None, Some(""));
    let refused = http.issue("refused", 0, None, false, None, None);
    http.ingest([receipt("w1", 1, 100, "", None)]);
    assert_eq!(http.attempts(&with_rid), 0);
    assert_eq!(http.unowned_for(&refused).count(), 1);
}

#[test]
fn direct_untrimmed_http_send_does_not_collide_with_open_gateway_body_rid() {
    let mut receipts = Receipts::default();
    let direct = receipts.issue("direct", 0, Some("a"), false, Some(" dup"), None);
    let _gw = receipts.issue("gw", 0, None, true, Some("bad id"), Some("dup"));
    receipts.ingest([
        receipt("a", 1, 100, "", Some("dup")),
        receipt("a", 2, 200, "dup", Some("smg-minted")),
    ]);
    assert_eq!(
        receipts.ambiguity(&direct),
        None,
        "direct HTTP send with `\" dup\"` must not collide on wire key `dup` with open gateway body.rid"
    );
    assert_eq!(receipts.attempts(&direct), 1);
}

#[test]
fn trimmed_http_header_collision_flags_ambiguity_on_both_owners() {
    let mut receipts = Receipts::default();
    let s1 = receipts.issue("s1", 0, None, false, Some(" dup"), None);
    receipts.rebind("s1", 0, "c1");
    let s2 = receipts.issue("s2", 0, None, false, Some("  dup"), None);
    receipts.rebind("s2", 0, "c2");
    receipts.ingest([
        receipt("a", 1, 100, "", Some("dup")),
        receipt("a", 2, 200, "", Some("dup")),
    ]);
    assert!(
        receipts.ambiguity(&s1).is_some(),
        "first owner of shared trimmed HTTP key `dup` must carry an ambiguity note"
    );
    assert!(
        receipts.ambiguity(&s2).is_some(),
        "second owner of shared trimmed HTTP key `dup` must carry an ambiguity note"
    );
}

#[test]
fn differing_custom_header_echo_does_not_collide_with_valid_trimmed_http_header() {
    let mut receipts = Receipts::default();
    let s1 = receipts.issue("s1", 0, None, false, Some(" alpha"), None);
    receipts.rebind("s1", 0, "beta");
    let s2 = receipts.issue("s2", 0, None, false, Some(" beta"), None);
    receipts.rebind("s2", 0, "alpha");
    receipts.ingest([
        receipt("a", 1, 100, "", Some("alpha")),
        receipt("a", 2, 200, "", Some("beta")),
    ]);
    assert_eq!(
        receipts.ambiguity(&s1),
        None,
        "custom-header echo `beta` must not pollute HTTP key map when trimmed `alpha` is valid"
    );
    assert_eq!(
        receipts.ambiguity(&s2),
        None,
        "custom-header echo `alpha` must not pollute HTTP key map when trimmed `beta` is valid"
    );
    assert_eq!(receipts.attempts(&s1), 1);
    assert_eq!(receipts.attempts(&s2), 1);
}
