use serde::de::value::{Error as DeError, StrDeserializer};

use super::*;

fn parse_hash(s: &str) -> Result<[u8; 32], DeError> {
    deserialize_sha256_hash(StrDeserializer::new(s))
}

fn parse_ts(s: &str) -> Result<u64, DeError> {
    deserialize_timestamp(StrDeserializer::new(s))
}

#[test]
fn deserialize_sha256_hash_rejects_signed_and_non_hex_and_accepts_valid_hex() {
    assert!(
        parse_hash(&"+a".repeat(32)).is_err(),
        "leading '+' inside hex pair must be rejected"
    );
    assert!(
        parse_hash(&"+0".repeat(32)).is_err(),
        "leading '+0' inside hex pair must be rejected"
    );
    assert!(parse_hash(&format!("{}+a", "00".repeat(31))).is_err());
    assert!(parse_hash(&"-1".repeat(32)).is_err());
    assert!(parse_hash(&"gg".repeat(32)).is_err());
    assert!(parse_hash(&"é".repeat(32)).is_err());
    assert!(parse_hash(&"0".repeat(63)).is_err());
    assert!(parse_hash(&"0".repeat(65)).is_err());

    let lower = "0123456789abcdef".repeat(4);
    let expected = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd,
        0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
        0xcd, 0xef,
    ];
    assert_eq!(parse_hash(&lower).unwrap(), expected);
    assert_eq!(parse_hash(&lower.to_ascii_uppercase()).unwrap(), expected);
}

#[test]
fn deserialize_timestamp_rejects_pre_epoch_and_post_2554_without_panicking() {
    for out_of_range in [
        "1969-12-31T23:59:59Z",
        "1969-12-31T23:59:59.999999999Z",
        "1900-01-01T00:00:00Z",
        "2554-07-21T23:34:33.709551616Z",
        "2554-07-21T23:34:34Z",
        "3000-01-01T00:00:00Z",
    ] {
        assert!(
            parse_ts(out_of_range).is_err(),
            "{out_of_range} must fail cleanly instead of panicking or wrapping"
        );
    }

    assert_eq!(parse_ts("1970-01-01T00:00:00Z").unwrap(), 0);
    assert_eq!(
        parse_ts("1970-01-01T00:00:01.250000000Z").unwrap(),
        1_250_000_000
    );
    assert_eq!(
        parse_ts("2554-07-21T23:34:33.709551615Z").unwrap(),
        u64::MAX
    );
    assert_eq!(parse_ts("123456789").unwrap(), 123_456_789);
    assert!(parse_ts("not-a-timestamp").is_err());
}

#[cfg(feature = "storage-hooks")]
#[test]
fn wasm_module_meta_json_round_trips_and_rejects_invalid_hex_or_timestamps() {
    let sample = |sha: &str, created_at: &str| {
        serde_json::json!({
            "name": "m",
            "file_path": "/tmp/m.wasm",
            "sha256_hash": sha,
            "size_bytes": 16,
            "created_at": created_at,
            "last_accessed_at": "1970-01-01T00:00:00Z",
            "access_count": 1,
            "attach_points": [],
        })
        .to_string()
    };

    let valid_sha = "ab".repeat(32);
    assert!(serde_json::from_str::<WasmModuleMeta>(&sample(
        &"+a".repeat(32),
        "2026-01-01T00:00:00Z"
    ))
    .is_err());
    assert!(
        serde_json::from_str::<WasmModuleMeta>(&sample(&valid_sha, "1969-12-31T23:59:59Z"))
            .is_err()
    );
    assert!(
        serde_json::from_str::<WasmModuleMeta>(&sample(&valid_sha, "3000-01-01T00:00:00Z"))
            .is_err()
    );

    for ts in [
        0u64,
        1_700_000_000_123_456_789,
        i64::MAX as u64 + 1,
        u64::MAX,
    ] {
        let meta = WasmModuleMeta {
            name: "m".into(),
            file_path: "m.wasm".into(),
            sha256_hash: [0xab; 32],
            size_bytes: 16,
            created_at: ts,
            last_accessed_at: ts,
            access_count: 1,
            attach_points: Vec::new(),
            wasm_bytes: Arc::new(Vec::new()),
        };
        let encoded = serde_json::to_string(&meta).unwrap();
        let decoded: WasmModuleMeta = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.sha256_hash, [0xab; 32]);
        assert_eq!(decoded.created_at, ts);
        assert_eq!(decoded.last_accessed_at, ts);
    }
}
