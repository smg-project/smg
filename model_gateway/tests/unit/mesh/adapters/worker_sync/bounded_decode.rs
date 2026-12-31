use super::*;

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

#[derive(serde::Serialize)]
struct LegacyWire {
    worker_id: String,
    model_id: String,
    url: String,
    health: bool,
    load: f64,
    version: u64,
    spec: Vec<u8>,
}

#[test]
fn decode_worker_state_rejects_inflated_lengths_with_size_limit() {
    let err = decode_worker_state(&u64::MAX.to_le_bytes()).expect_err("u64::MAX must fail");
    assert!(
        matches!(*err, bincode::ErrorKind::SizeLimit),
        "expected SizeLimit for u64::MAX worker_id, got {err:?}"
    );

    let mut bad_spec = Vec::new();
    push_str(&mut bad_spec, "w-1");
    push_str(&mut bad_spec, "llama-3");
    push_str(&mut bad_spec, "http://10.0.0.1:8000");
    bad_spec.push(1);
    bad_spec.extend_from_slice(&0.5f64.to_le_bytes());
    push_u64(&mut bad_spec, 3);
    push_u64(&mut bad_spec, u64::MAX);
    let err = decode_worker_state(&bad_spec).expect_err("inflated spec must fail");
    assert!(
        matches!(*err, bincode::ErrorKind::SizeLimit),
        "expected SizeLimit for inflated spec, got {err:?}"
    );

    let mut bad_model = Vec::new();
    push_str(&mut bad_model, "w-1");
    push_u64(&mut bad_model, 1_000_000);
    let err = decode_worker_state(&bad_model).expect_err("inflated model_id must fail");
    assert!(
        matches!(*err, bincode::ErrorKind::SizeLimit),
        "expected SizeLimit for inflated model_id, got {err:?}"
    );

    // health(1) + load(8) + version(8) = 17 fixed bytes; 16 must fail UnexpectedEof.
    let mut short_fixed = Vec::new();
    push_str(&mut short_fixed, "w-1");
    push_str(&mut short_fixed, "m");
    push_str(&mut short_fixed, "u");
    short_fixed.extend_from_slice(&[0u8; 16]);
    let err = decode_worker_state(&short_fixed).expect_err("truncated fixed fields must fail");
    assert!(
        matches!(
            *err,
            bincode::ErrorKind::Io(ref io_err) if io_err.kind() == std::io::ErrorKind::UnexpectedEof
        ),
        "expected UnexpectedEof, got {err:?}"
    );
}

#[test]
fn decode_worker_state_round_trips_current_legacy_and_store_matches() {
    let state = sample_state("w-1", "http://10.0.0.1:8000");
    let raw = bincode::serialize(&state).unwrap();
    assert_eq!(decode_worker_state(&raw).unwrap(), state);

    let mut with_trailing = raw.clone();
    with_trailing.extend_from_slice(&[0xca, 0xfe]);
    assert_eq!(decode_worker_state(&with_trailing).unwrap(), state);

    let legacy = LegacyWire {
        worker_id: "w-legacy".into(),
        model_id: "llama-3".into(),
        url: "http://10.0.0.2:8000".into(),
        health: true,
        load: 0.25,
        version: 7,
        spec: b"{}".to_vec(),
    };
    let legacy_raw = bincode::serialize(&legacy).unwrap();
    let decoded = decode_worker_state(&legacy_raw).unwrap();
    assert_eq!(decoded.worker_id, "w-legacy");
    assert_eq!(decoded.spec, b"{}");
    assert_eq!(decoded.owner, "");

    let mut bad_owner_utf8 = legacy_raw.clone();
    push_u64(&mut bad_owner_utf8, 2);
    bad_owner_utf8.extend_from_slice(&[0xff, 0xfe]);
    let fallback = decode_worker_state(&bad_owner_utf8).unwrap();
    assert_eq!(fallback.worker_id, "w-legacy");
    assert_eq!(fallback.owner, "");

    let mesh = MeshKV::new("node-a".into());
    let ns = worker_namespace(&mesh);
    let reg = Arc::new(WorkerRegistry::new());
    let adapter = WorkerSyncAdapter::new(Arc::clone(&ns), reg, "node-a".into(), empty_cluster());
    let id = WorkerId::from_string("w-1".into());
    let key = format!("{PREFIX}w-1");

    ns.put(&key, raw);
    assert!(adapter.store_matches(&id, &state));

    ns.put(&key, u64::MAX.to_le_bytes().to_vec());
    assert!(!adapter.store_matches(&id, &state));

    let mut bad_owner = legacy_raw;
    push_u64(&mut bad_owner, u64::MAX);
    ns.put(&key, bad_owner);
    assert!(!adapter.store_matches(&id, &state));
}
