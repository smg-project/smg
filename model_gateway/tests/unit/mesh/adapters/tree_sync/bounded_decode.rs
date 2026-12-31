use super::*;

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

fn assert_decode_size_limit<T: BoundedDecodeCheck>(label: &str, bytes: Vec<u8>) {
    let mut err_kind = None;
    let decoded = T::run_decode(&[Bytes::from(bytes)], |err| {
        err_kind = Some(format!("{err:?}"));
        assert!(
            matches!(**err, bincode::ErrorKind::SizeLimit),
            "{label}: expected ErrorKind::SizeLimit, got {err:?}"
        );
    });
    assert!(decoded.is_none(), "{label}: crafted payload must fail");
    assert!(
        err_kind.is_some(),
        "{label}: error callback must be invoked"
    );
}

trait BoundedDecodeCheck: Sized {
    fn run_decode(fragments: &[Bytes], on_error: impl FnOnce(&bincode::Error)) -> Option<Self>;
}

impl BoundedDecodeCheck for Vec<TreeDelta> {
    fn run_decode(fragments: &[Bytes], on_error: impl FnOnce(&bincode::Error)) -> Option<Self> {
        decode(fragments, on_error)
    }
}

impl BoundedDecodeCheck for TreeRepairRequest {
    fn run_decode(fragments: &[Bytes], on_error: impl FnOnce(&bincode::Error)) -> Option<Self> {
        decode(fragments, on_error)
    }
}

impl BoundedDecodeCheck for TreeRepairPage {
    fn run_decode(fragments: &[Bytes], on_error: impl FnOnce(&bincode::Error)) -> Option<Self> {
        decode(fragments, on_error)
    }
}

#[test]
fn decode_rejects_inflated_length_prefixes_with_size_limit() {
    assert_decode_size_limit::<Vec<TreeDelta>>("u64_max_deltas", u64::MAX.to_le_bytes().to_vec());
    assert_decode_size_limit::<Vec<TreeDelta>>(
        "large_delta_count",
        1_000_000u64.to_le_bytes().to_vec(),
    );

    // 2 deltas require 56 bytes (2 * 28); 55 must fail SizeLimit.
    let mut delta_over_bound = Vec::new();
    push_u64(&mut delta_over_bound, 2);
    delta_over_bound.resize(8 + 55, 0);
    assert_decode_size_limit::<Vec<TreeDelta>>("deltas_just_over_bound", delta_over_bound);

    let mut delta_bad_url = Vec::new();
    push_u64(&mut delta_bad_url, 1);
    push_u32(&mut delta_bad_url, 0);
    push_u64(&mut delta_bad_url, 42);
    push_u64(&mut delta_bad_url, u64::MAX);
    push_u64(&mut delta_bad_url, 0);
    assert_decode_size_limit::<Vec<TreeDelta>>("delta_huge_url", delta_bad_url);

    let mut req_bad_cursor = Vec::new();
    push_u64(&mut req_bad_cursor, 16);
    req_bad_cursor.extend_from_slice(&[0u8; 16]);
    push_str(&mut req_bad_cursor, "peer-a");
    push_str(&mut req_bad_cursor, "peer-b");
    push_str(&mut req_bad_cursor, "llama");
    push_u32(&mut req_bad_cursor, 0);
    req_bad_cursor.push(1);
    push_u64(&mut req_bad_cursor, u64::MAX);
    assert_decode_size_limit::<TreeRepairRequest>("req_huge_cursor", req_bad_cursor);

    let page_prefix = || {
        let mut b = Vec::new();
        push_u64(&mut b, 16);
        b.extend_from_slice(&[0u8; 16]);
        push_str(&mut b, "m");
        push_u32(&mut b, 0);
        push_u32(&mut b, 0);
        b
    };

    // 2 RepairEntries require 40 bytes (2 * 20); 39 must fail SizeLimit.
    let mut page_entries_over = page_prefix();
    push_u64(&mut page_entries_over, 2);
    let header_len = page_entries_over.len();
    page_entries_over.resize(header_len + 39, 0);
    assert_decode_size_limit::<TreeRepairPage>("page_entries_just_over_bound", page_entries_over);

    let mut page_tokens_over = page_prefix();
    push_u64(&mut page_tokens_over, 1);
    push_u32(&mut page_tokens_over, 1);
    push_u64(&mut page_tokens_over, 2);
    let cur = page_tokens_over.len();
    page_tokens_over.resize(cur + 7, 0);
    assert_decode_size_limit::<TreeRepairPage>("page_tokens_just_over_bound", page_tokens_over);

    // 2 tenants require 32 bytes (2 * 16); 31 must fail SizeLimit.
    let mut page_tenants_over = page_prefix();
    push_u64(&mut page_tenants_over, 1);
    push_u32(&mut page_tenants_over, 0);
    push_str(&mut page_tenants_over, "");
    push_u64(&mut page_tenants_over, 2);
    let cur = page_tenants_over.len();
    page_tenants_over.resize(cur + 31, 0);
    assert_decode_size_limit::<TreeRepairPage>("page_tenants_just_over_bound", page_tenants_over);

    let mut page_bad_idle = page_prefix();
    push_u64(&mut page_bad_idle, 0);
    page_bad_idle.push(0);
    page_bad_idle.push(1);
    push_u64(&mut page_bad_idle, u64::MAX);
    assert_decode_size_limit::<TreeRepairPage>("page_huge_idle_outer", page_bad_idle);

    let mut page_idle_outer_over = page_prefix();
    push_u64(&mut page_idle_outer_over, 0);
    page_idle_outer_over.push(0);
    page_idle_outer_over.push(1);
    push_u64(&mut page_idle_outer_over, 2);
    let cur = page_idle_outer_over.len();
    page_idle_outer_over.resize(cur + 15, 0);
    assert_decode_size_limit::<TreeRepairPage>("page_idle_outer_over", page_idle_outer_over);

    let mut page_idle_inner_over = page_prefix();
    push_u64(&mut page_idle_inner_over, 0);
    page_idle_inner_over.push(0);
    page_idle_inner_over.push(1);
    push_u64(&mut page_idle_inner_over, 1);
    push_u64(&mut page_idle_inner_over, 2);
    let cur = page_idle_inner_over.len();
    page_idle_inner_over.resize(cur + 7, 0);
    assert_decode_size_limit::<TreeRepairPage>("page_idle_inner_over", page_idle_inner_over);
}

#[test]
fn decode_round_trips_single_multi_and_empty_fragments_with_exact_boundaries() {
    let mut empty_err = false;
    assert!(decode::<Vec<TreeDelta>>(&[], |_| empty_err = true).is_none());
    assert!(empty_err);

    let minimal_deltas = vec![
        TreeDelta {
            tree_kind: TreeKind::String,
            node_hash: 1,
            worker_url: String::new(),
            epoch: 0,
        },
        TreeDelta {
            tree_kind: TreeKind::Token,
            node_hash: 2,
            worker_url: String::new(),
            epoch: 9,
        },
    ];
    let delta_bytes = bincode::serialize(&minimal_deltas).unwrap();
    assert_eq!(delta_bytes.len(), 8 + 56);
    assert_eq!(
        decode::<Vec<TreeDelta>>(&[Bytes::from(delta_bytes.clone())], |e| panic!("{e}")),
        Some(minimal_deltas.clone())
    );
    let split = delta_bytes.len() / 2;
    let frags = [
        Bytes::copy_from_slice(&delta_bytes[..split]),
        Bytes::copy_from_slice(&delta_bytes[split..]),
    ];
    assert_eq!(
        decode::<Vec<TreeDelta>>(&frags, |e| panic!("{e}")),
        Some(minimal_deltas.clone())
    );

    let mut with_trailing = delta_bytes;
    with_trailing.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
    assert_eq!(
        decode::<Vec<TreeDelta>>(&[Bytes::from(with_trailing)], |e| panic!("{e}")),
        Some(minimal_deltas)
    );

    for cursor in [None, Some(bincode::serialize(&42u64).unwrap())] {
        let req = TreeRepairRequest {
            session_id: Uuid::now_v7(),
            requester_peer_id: "node-a".into(),
            target_peer_id: "node-b".into(),
            model_id: "llama-3".into(),
            tree_kind: TreeKind::Token,
            cursor,
            reason: RepairReason::UnknownHash(7),
        };
        let raw = bincode::serialize(&req).unwrap();
        assert_eq!(
            decode::<TreeRepairRequest>(&[Bytes::from(raw)], |e| panic!("{e}")),
            Some(req)
        );
    }

    let mut bad_opt_tag = Vec::new();
    push_u64(&mut bad_opt_tag, 16);
    bad_opt_tag.extend_from_slice(&[0u8; 16]);
    push_str(&mut bad_opt_tag, "a");
    push_str(&mut bad_opt_tag, "b");
    push_str(&mut bad_opt_tag, "m");
    push_u32(&mut bad_opt_tag, 0);
    bad_opt_tag.push(2);
    let mut tag_err = false;
    assert!(
        decode::<TreeRepairRequest>(&[Bytes::from(bad_opt_tag)], |e| {
            tag_err = matches!(**e, bincode::ErrorKind::InvalidTagEncoding(2));
        })
        .is_none()
    );
    assert!(tag_err);

    let rich_page = TreeRepairPage {
        session_id: Uuid::now_v7(),
        model_id: "m".into(),
        tree_kind: TreeKind::Token,
        page_index: 2,
        entries: vec![
            RepairEntry::String {
                path: "hello".into(),
                tenants: vec![(Arc::from("w1"), 10), (Arc::from("w2"), 20)],
            },
            RepairEntry::Token {
                tokens: vec![1, 2, 3],
                tenants: vec![(Arc::from("w1"), 30), (Arc::from("w3"), 40)],
            },
        ],
        next_cursor: Some(bincode::serialize(&99u64).unwrap()),
        is_last: false,
        idle_secs: vec![vec![5, 10, 15], vec![20, 25]],
    };
    let page_raw = bincode::serialize(&rich_page).unwrap();
    assert_eq!(
        decode::<TreeRepairPage>(&[Bytes::from(page_raw.clone())], |e| panic!("{e}")),
        Some(rich_page.clone())
    );
    let mid = page_raw.len() / 2;
    assert_eq!(
        decode::<TreeRepairPage>(
            &[
                Bytes::copy_from_slice(&page_raw[..mid]),
                Bytes::copy_from_slice(&page_raw[mid..]),
            ],
            |e| panic!("{e}"),
        ),
        Some(rich_page)
    );

    #[derive(Serialize)]
    struct LegacyPage {
        session_id: Uuid,
        model_id: String,
        tree_kind: TreeKind,
        page_index: u32,
        entries: Vec<RepairEntry>,
        next_cursor: Option<Vec<u8>>,
        is_last: bool,
    }
    let legacy = LegacyPage {
        session_id: Uuid::now_v7(),
        model_id: "m".into(),
        tree_kind: TreeKind::String,
        page_index: 0,
        entries: vec![
            RepairEntry::String {
                path: String::new(),
                tenants: Vec::new(),
            },
            RepairEntry::String {
                path: String::new(),
                tenants: Vec::new(),
            },
        ],
        next_cursor: None,
        is_last: true,
    };
    let legacy_raw = bincode::serialize(&legacy).unwrap();
    let decoded = decode::<TreeRepairPage>(&[Bytes::from(legacy_raw)], |e| panic!("{e}")).unwrap();
    assert_eq!(decoded.entries.len(), 2);
    assert!(decoded.idle_secs.is_empty());

    let mut bad_entry_tag = Vec::new();
    push_u64(&mut bad_entry_tag, 16);
    bad_entry_tag.extend_from_slice(&[0u8; 16]);
    push_str(&mut bad_entry_tag, "m");
    push_u32(&mut bad_entry_tag, 0);
    push_u32(&mut bad_entry_tag, 0);
    push_u64(&mut bad_entry_tag, 1);
    push_u32(&mut bad_entry_tag, 9);
    bad_entry_tag.resize(bad_entry_tag.len() + 24, 0);
    let mut bad_variant = false;
    assert!(
        decode::<TreeRepairPage>(&[Bytes::from(bad_entry_tag)], |e| {
            bad_variant = matches!(**e, bincode::ErrorKind::InvalidTagEncoding(9));
        })
        .is_none()
    );
    assert!(bad_variant);

    let mut cursor_with_trailing = 12345u64.to_le_bytes().to_vec();
    cursor_with_trailing.extend_from_slice(&[1, 2, 3]);
    assert_eq!(decode_cursor(Some(&12345u64.to_le_bytes())), 12345);
    assert_eq!(decode_cursor(Some(&cursor_with_trailing)), 12345);
    assert_eq!(decode_cursor(Some(&[1, 2, 3])), 0);
    assert_eq!(decode_cursor(None), 0);
}
