use super::*;

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[test]
fn from_bytes_rejects_inflated_node_tenant_and_string_lengths_with_size_limit() {
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("u64_max_nodes", u64::MAX.to_le_bytes().to_vec()),
        ("million_nodes", 1_000_000u64.to_le_bytes().to_vec()),
        (
            "nodes_just_over_wire_bound",
            // 2 nodes require at least 40 remaining bytes; 39 must fail SizeLimit.
            {
                let mut b = Vec::new();
                push_u64(&mut b, 2);
                b.resize(8 + 39, 0);
                b
            },
        ),
        ("u64_max_edge_len", {
            let mut b = Vec::new();
            push_u64(&mut b, 1);
            push_u64(&mut b, u64::MAX);
            b.resize(8 + 20, 0);
            b
        }),
        ("edge_len_exceeds_remaining", {
            let mut b = Vec::new();
            push_u64(&mut b, 1);
            push_u64(&mut b, 100);
            b.resize(8 + 20, 0);
            b
        }),
        ("u64_max_tenants", {
            let mut b = Vec::new();
            push_u64(&mut b, 1);
            push_u64(&mut b, 0);
            push_u64(&mut b, u64::MAX);
            push_u32(&mut b, 0);
            b
        }),
        (
            "tenants_just_over_wire_bound",
            // 2 tenants require at least 32 remaining bytes; 31 must fail SizeLimit.
            {
                let mut b = Vec::new();
                push_u64(&mut b, 1);
                push_u64(&mut b, 0);
                push_u64(&mut b, 2);
                b.resize(24 + 31, 0);
                b
            },
        ),
        ("u64_max_tenant_name", {
            let mut b = Vec::new();
            push_u64(&mut b, 1);
            push_u64(&mut b, 0);
            push_u64(&mut b, 1);
            push_u64(&mut b, u64::MAX);
            b.resize(24 + 16, 0);
            b
        }),
    ];

    for (label, bytes) in cases {
        let err = TreeSnapshot::from_bytes(&bytes)
            .expect_err(&format!("{label}: crafted length prefix must fail"));
        assert!(
            matches!(*err, bincode::ErrorKind::SizeLimit),
            "{label}: expected ErrorKind::SizeLimit, got {err:?}"
        );
    }
}

#[test]
fn from_bytes_rejects_truncated_headers_and_invalid_utf8() {
    let empty_err = TreeSnapshot::from_bytes(&[]).expect_err("empty buffer must fail");
    assert!(matches!(*empty_err, bincode::ErrorKind::Io(_)));

    let short_header_err =
        TreeSnapshot::from_bytes(&[1, 2, 3, 4, 5, 6, 7]).expect_err("short header must fail");
    assert!(matches!(*short_header_err, bincode::ErrorKind::Io(_)));

    // 1 node with 4-byte edge and 0 tenants (20 bytes after node_count), missing 4-byte child_count.
    let mut missing_child_count = Vec::new();
    push_u64(&mut missing_child_count, 1);
    push_u64(&mut missing_child_count, 4);
    missing_child_count.extend_from_slice(b"abcd");
    push_u64(&mut missing_child_count, 0);
    let err =
        TreeSnapshot::from_bytes(&missing_child_count).expect_err("missing child_count must fail");
    assert!(
        matches!(*err, bincode::ErrorKind::Io(_)),
        "expected UnexpectedEof Io error, got {err:?}"
    );

    // 1 node with empty edge, 1 tenant with 8-byte name (16 bytes after tenant_count), missing 8-byte epoch.
    let mut missing_epoch = Vec::new();
    push_u64(&mut missing_epoch, 1);
    push_u64(&mut missing_epoch, 0);
    push_u64(&mut missing_epoch, 1);
    push_u64(&mut missing_epoch, 8);
    missing_epoch.extend_from_slice(b"worker-1");
    let err = TreeSnapshot::from_bytes(&missing_epoch).expect_err("missing epoch must fail");
    assert!(
        matches!(*err, bincode::ErrorKind::Io(_)),
        "expected UnexpectedEof Io error, got {err:?}"
    );

    // Invalid UTF-8 in edge.
    let mut bad_edge = Vec::new();
    push_u64(&mut bad_edge, 1);
    push_u64(&mut bad_edge, 2);
    bad_edge.extend_from_slice(&[0xff, 0xfe]);
    push_u64(&mut bad_edge, 0);
    push_u32(&mut bad_edge, 0);
    let err = TreeSnapshot::from_bytes(&bad_edge).expect_err("invalid UTF-8 edge must fail");
    assert!(matches!(*err, bincode::ErrorKind::InvalidUtf8Encoding(_)));

    // Invalid UTF-8 in tenant name.
    let mut bad_tenant = Vec::new();
    push_u64(&mut bad_tenant, 1);
    push_u64(&mut bad_tenant, 0);
    push_u64(&mut bad_tenant, 1);
    push_u64(&mut bad_tenant, 2);
    bad_tenant.extend_from_slice(&[0xff, 0xfe]);
    push_u64(&mut bad_tenant, 7);
    push_u32(&mut bad_tenant, 0);
    let err = TreeSnapshot::from_bytes(&bad_tenant).expect_err("invalid UTF-8 tenant must fail");
    assert!(matches!(*err, bincode::ErrorKind::InvalidUtf8Encoding(_)));
}

#[test]
fn from_bytes_round_trips_exact_minimum_boundaries_large_snapshots_and_trailing_bytes() {
    // Exact minimum wire boundary for nodes (20 bytes/node) and tenants (16 bytes/tenant).
    let minimal_nodes = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: Vec::new(),
                child_count: 0,
            },
            SnapshotNode {
                edge: String::new(),
                tenants: vec![(String::new(), 0)],
                child_count: u32::MAX,
            },
        ],
    };
    let min_bytes = minimal_nodes.to_bytes().unwrap();
    assert_eq!(TreeSnapshot::from_bytes(&min_bytes).unwrap(), minimal_nodes);

    // Trailing bytes remain allowed, matching bincode::deserialize parity (including exact
    // multiples of MIN_NODE_WIRE_BYTES / MIN_TENANT_WIRE_BYTES).
    let mut with_trailing = min_bytes.clone();
    with_trailing.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
    assert_eq!(
        TreeSnapshot::from_bytes(&with_trailing).unwrap(),
        minimal_nodes
    );

    let single_tenant = TreeSnapshot {
        nodes: vec![SnapshotNode {
            edge: String::new(),
            tenants: vec![(String::new(), 0)],
            child_count: 0,
        }],
    };
    let mut tenant_mod16 = single_tenant.to_bytes().unwrap();
    tenant_mod16.extend_from_slice(&[0u8; 12]);
    assert_eq!(
        TreeSnapshot::from_bytes(&tenant_mod16).unwrap(),
        single_tenant
    );

    // Realistic large snapshot with unicode edges, multiple tenants, and extreme epochs.
    let large = TreeSnapshot {
        nodes: (0..2_000u32)
            .map(|i| SnapshotNode {
                edge: format!("prefix-{i}-αβγ"),
                tenants: (0..4u64)
                    .map(|t| {
                        (
                            format!("http://worker-{t}:8000"),
                            if t == 3 { u64::MAX } else { i as u64 * 10 + t },
                        )
                    })
                    .collect(),
                child_count: i % 5,
            })
            .collect(),
    };
    let large_bytes = large.to_bytes().unwrap();
    assert!(large_bytes.len() > 200_000);
    assert_eq!(TreeSnapshot::from_bytes(&large_bytes).unwrap(), large);
}
