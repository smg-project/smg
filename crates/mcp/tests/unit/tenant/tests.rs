use super::*;

#[test]
fn test_tenant_id() {
    let id = TenantId::new("tenant-123");
    assert_eq!(id.as_str(), "tenant-123");
    assert_eq!(id.to_string(), "tenant-123");
}

#[test]
fn test_session_id_default() {
    let id1 = SessionId::default();
    let id2 = SessionId::default();
    assert_ne!(id1, id2);
}

#[test]
fn session_id_default_formats_lowercase_hyphenated_uuid_v7() {
    let id = SessionId::default();
    let raw = id.as_str();
    assert_eq!(raw.len(), 36);
    assert_eq!(raw, raw.to_ascii_lowercase());
    let parsed = uuid::Uuid::parse_str(raw).expect("valid UUID");
    assert_eq!(parsed.get_version(), Some(uuid::Version::SortRand));
    assert_eq!(parsed.to_string(), raw);
}

#[test]
fn tenant_and_session_id_serde_roundtrip_borrowed_escaped_owned_and_invalid() {
    let cases = [
        (r#""tenant-1""#, "tenant-1"),
        (r#""""#, ""),
        (r#""line1\n\"quoted\"\u0021""#, "line1\n\"quoted\"!"),
        (r#""テナント-αβγ""#, "テナント-αβγ"),
    ];

    for (json, want) in cases {
        let tid: TenantId = serde_json::from_str(json).expect("borrowed/escaped TenantId");
        assert_eq!(tid.as_str(), want);
        assert_eq!(
            serde_json::to_string(&tid).unwrap(),
            serde_json::to_string(want).unwrap()
        );

        let sid: SessionId = serde_json::from_str(json).expect("borrowed/escaped SessionId");
        assert_eq!(sid.as_str(), want);
        assert_eq!(
            serde_json::to_string(&sid).unwrap(),
            serde_json::to_string(want).unwrap()
        );

        // Non-borrowing deserializer paths (Value and reader).
        let owned_tid: TenantId = serde_json::from_value(serde_json::json!(want)).unwrap();
        assert_eq!(owned_tid, tid);
        let reader_sid: SessionId = serde_json::from_reader(json.as_bytes()).unwrap();
        assert_eq!(reader_sid, sid);
    }

    for bad in ["123", "null", "true", "[]", "{}"] {
        let err_t = serde_json::from_str::<TenantId>(bad).expect_err(bad);
        assert!(err_t.to_string().contains("a string"), "{bad}: {err_t}");
        let err_s = serde_json::from_str::<SessionId>(bad).expect_err(bad);
        assert!(err_s.to_string().contains("a string"), "{bad}: {err_s}");
    }
}
