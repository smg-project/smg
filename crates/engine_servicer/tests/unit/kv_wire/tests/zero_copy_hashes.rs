use rmpv::Value as MsgValue;
use serde::de::value::{Error as DeError, I128Deserializer, U64Deserializer};

use super::*;

fn encode_rmpv(value: &MsgValue) -> Vec<u8> {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, value).expect("encodes msgpack");
    bytes
}

fn decode_both(bytes: &[u8]) -> (WireBatch, WireBatch) {
    let borrowed: WireBatch = rmp_serde::from_slice(bytes).expect("from_slice decodes");
    let owned: WireBatch = rmp_serde::from_read(bytes).expect("from_read decodes");
    assert_eq!(borrowed.events, owned.events);
    (borrowed, owned)
}

fn map_store(hashes: MsgValue, parent: Option<MsgValue>) -> MsgValue {
    let mut entries = vec![
        (MsgValue::from("type"), MsgValue::from("BlockStored")),
        (MsgValue::from("block_hashes"), hashes),
        (
            MsgValue::from("token_ids"),
            MsgValue::Array(vec![
                MsgValue::from(1),
                MsgValue::from(2),
                MsgValue::from(3),
                MsgValue::from(4),
            ]),
        ),
        (MsgValue::from("block_size"), MsgValue::from(4)),
        (MsgValue::from("medium"), MsgValue::from("GPU")),
    ];
    if let Some(p) = parent {
        entries.push((MsgValue::from("parent_block_hash"), p));
    }
    MsgValue::Map(entries)
}

fn map_remove(hashes: MsgValue) -> MsgValue {
    MsgValue::Map(vec![
        (MsgValue::from("type"), MsgValue::from("BlockRemoved")),
        (MsgValue::from("block_hashes"), hashes),
        (MsgValue::from("medium"), MsgValue::from("GPU")),
    ])
}

#[test]
fn hashes_and_parent_decode_every_int_byte_and_nil_form_identically_from_slice_and_read() {
    let short_bytes = vec![0x12u8, 0x34, 0x56];
    let exact8 = 0x0102_0304_0506_0708u64.to_be_bytes().to_vec();
    let mut digest32 = vec![0xAAu8; 32];
    digest32[24..32].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_be_bytes());
    let mut long64 = vec![0x55u8; 64];
    long64[56..64].copy_from_slice(&0x1122_3344_5566_7788u64.to_be_bytes());

    let expected_hashes = vec![
        BlockHash(0),
        BlockHash(42),
        BlockHash(-7),
        BlockHash(i64::MIN),
        BlockHash(u64::MAX as i64),
        BlockHash(0),
        BlockHash(low64_big_endian(&short_bytes) as i64),
        BlockHash(0x0102_0304_0506_0708),
        BlockHash(0xDEAD_BEEF_CAFE_BABEu64 as i64),
        BlockHash(0x1122_3344_5566_7788),
    ];
    let wire_hashes = MsgValue::Array(vec![
        MsgValue::from(0u64),
        MsgValue::from(42u64),
        MsgValue::from(-7i64),
        MsgValue::from(i64::MIN),
        MsgValue::from(u64::MAX),
        MsgValue::Binary(Vec::new()),
        MsgValue::Binary(short_bytes.clone()),
        MsgValue::Binary(exact8.clone()),
        MsgValue::Binary(digest32.clone()),
        MsgValue::Binary(long64.clone()),
    ]);

    let parent_cases: Vec<(Option<MsgValue>, Option<BlockHash>)> = vec![
        (None, None),
        (Some(MsgValue::Nil), None),
        (Some(MsgValue::from(0u64)), Some(BlockHash(0))),
        (
            Some(MsgValue::from(u64::MAX)),
            Some(BlockHash(u64::MAX as i64)),
        ),
        (Some(MsgValue::from(-99i64)), Some(BlockHash(-99))),
        (Some(MsgValue::Binary(Vec::new())), Some(BlockHash(0))),
        (
            Some(MsgValue::Binary(short_bytes)),
            Some(BlockHash(0x0012_3456)),
        ),
        (
            Some(MsgValue::Binary(exact8)),
            Some(BlockHash(0x0102_0304_0506_0708)),
        ),
        (
            Some(MsgValue::Binary(digest32.clone())),
            Some(BlockHash(0xDEAD_BEEF_CAFE_BABEu64 as i64)),
        ),
        (
            Some(MsgValue::Binary(long64)),
            Some(BlockHash(0x1122_3344_5566_7788)),
        ),
    ];

    for (parent_wire, expected_parent) in parent_cases {
        let map_ev = map_store(wire_hashes.clone(), parent_wire.clone());
        let rem_ev = map_remove(wire_hashes.clone());
        let pos_ev = MsgValue::Array(vec![
            MsgValue::from("BlockStored"),
            wire_hashes.clone(),
            parent_wire.unwrap_or(MsgValue::Nil),
            MsgValue::Array(vec![
                MsgValue::from(1),
                MsgValue::from(2),
                MsgValue::from(3),
                MsgValue::from(4),
            ]),
            MsgValue::from(4),
            MsgValue::Nil,
            MsgValue::from("GPU"),
        ]);
        let batch_bytes = encode_rmpv(&MsgValue::Array(vec![
            MsgValue::F64(1.0),
            MsgValue::Array(vec![map_ev, rem_ev, pos_ev]),
            MsgValue::from(0),
        ]));
        let (decoded, _) = decode_both(&batch_bytes);
        assert_eq!(decoded.events.len(), 3);
        match &decoded.events[0] {
            WireEvent::BlockStored(s) => {
                assert_eq!(s.block_hashes, expected_hashes);
                assert_eq!(s.parent_block_hash, expected_parent);
            }
            other => panic!("expected map BlockStored, got {other:?}"),
        }
        match &decoded.events[1] {
            WireEvent::BlockRemoved(r) => assert_eq!(r.block_hashes, expected_hashes),
            other => panic!("expected map BlockRemoved, got {other:?}"),
        }
        match &decoded.events[2] {
            WireEvent::BlockStored(s) => {
                assert_eq!(s.block_hashes, expected_hashes);
                assert_eq!(s.parent_block_hash, expected_parent);
            }
            other => panic!("expected positional BlockStored, got {other:?}"),
        }
    }

    // Directly exercise `visit_none` and `visit_some` on `LooseHashVisitor`.
    struct OptDeser(Option<u64>);
    impl<'de> Deserializer<'de> for OptDeser {
        type Error = DeError;
        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            match self.0 {
                None => visitor.visit_none(),
                Some(v) => visitor.visit_some(U64Deserializer::<Self::Error>::new(v)),
            }
        }
        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }
    assert_eq!(
        LooseHash::deserialize(OptDeser(None)).expect("none"),
        LooseHash::Nil
    );
    assert_eq!(
        LooseHash::deserialize(OptDeser(Some(77))).expect("some"),
        LooseHash::Hash(BlockHash(77))
    );
    let err = LooseHash::deserialize(I128Deserializer::<DeError>::new(1))
        .expect_err("i128 is rejected via Visitor::expecting");
    assert!(err.to_string().contains("a block hash"), "{err}");
    // Raw bytes in a non-hash `Loose` field (e.g. `medium`) are ignored without panicking.
    let bytes_medium = encode_rmpv(&MsgValue::Array(vec![
        MsgValue::F64(1.0),
        MsgValue::Array(vec![MsgValue::Map(vec![
            (MsgValue::from("type"), MsgValue::from("BlockRemoved")),
            (
                MsgValue::from("block_hashes"),
                MsgValue::Array(vec![MsgValue::from(5)]),
            ),
            (MsgValue::from("medium"), MsgValue::Binary(vec![0xAA, 0xBB])),
        ])]),
        MsgValue::from(0),
    ]));
    let (decoded_bm, _) = decode_both(&bytes_medium);
    match &decoded_bm.events[0] {
        WireEvent::BlockRemoved(r) => assert_eq!(r.tail.medium, None),
        other => panic!("expected BlockRemoved, got {other:?}"),
    }
    let some_via_visitor: LooseHash = serde_json::from_value(json!(null)).expect("null");
    assert_eq!(some_via_visitor, LooseHash::Nil);
    let owned_bytes_val = MsgValue::Binary(digest32);
    let from_owned_rmpv: LooseHash = rmpv::ext::from_value(owned_bytes_val).expect("rmpv binary");
    assert_eq!(
        from_owned_rmpv,
        LooseHash::Hash(BlockHash(0xDEAD_BEEF_CAFE_BABEu64 as i64))
    );
}

#[test]
fn malformed_hash_and_parent_inputs_skip_only_that_event_and_keep_tail() {
    let bad_values = vec![
        MsgValue::Boolean(true),
        MsgValue::F64(1.5),
        MsgValue::from("not-a-hash"),
        MsgValue::Array(vec![MsgValue::from(1), MsgValue::from(2)]),
        MsgValue::Map(vec![(MsgValue::from("k"), MsgValue::from("v"))]),
    ];

    // Malformed parent_block_hash (every non-int, non-bytes, non-nil type).
    for bad in &bad_values {
        let sentinel = map_remove(MsgValue::Array(vec![MsgValue::from(7)]));
        let bytes = encode_rmpv(&MsgValue::Array(vec![
            MsgValue::F64(2.0),
            MsgValue::Array(vec![
                map_store(MsgValue::Array(vec![MsgValue::from(1)]), Some(bad.clone())),
                sentinel,
            ]),
            MsgValue::from(0),
        ]));
        let (decoded, _) = decode_both(&bytes);
        assert_eq!(decoded.events.len(), 2);
        match &decoded.events[0] {
            WireEvent::MalformedStored { field, tail } => {
                assert_eq!(*field, "parent_block_hash");
                assert_eq!(tail.medium.as_deref(), Some("GPU"));
            }
            other => panic!("expected MalformedStored for parent {bad:?}, got {other:?}"),
        }
        assert!(matches!(decoded.events[1], WireEvent::BlockRemoved(_)));
    }

    // Malformed element inside block_hashes (including Nil, with trailing elements to drain).
    let mut bad_elems = bad_values;
    bad_elems.push(MsgValue::Nil);
    for bad in &bad_elems {
        let hashes = MsgValue::Array(vec![
            MsgValue::from(1),
            bad.clone(),
            MsgValue::from(2),
            MsgValue::from(3),
        ]);
        let sentinel = map_remove(MsgValue::Array(vec![MsgValue::from(9)]));
        let bytes = encode_rmpv(&MsgValue::Array(vec![
            MsgValue::F64(3.0),
            MsgValue::Array(vec![
                map_store(hashes.clone(), None),
                map_remove(hashes),
                sentinel,
            ]),
            MsgValue::from(0),
        ]));
        let (decoded, _) = decode_both(&bytes);
        assert_eq!(decoded.events.len(), 3);
        match &decoded.events[0] {
            WireEvent::MalformedStored { field, tail } => {
                assert_eq!(*field, "block_hashes");
                assert_eq!(tail.medium.as_deref(), Some("GPU"));
            }
            other => panic!("expected MalformedStored for elem {bad:?}, got {other:?}"),
        }
        match &decoded.events[1] {
            WireEvent::MalformedRemoved { field, tail } => {
                assert_eq!(*field, "block_hashes");
                assert_eq!(tail.medium.as_deref(), Some("GPU"));
            }
            other => panic!("expected MalformedRemoved for elem {bad:?}, got {other:?}"),
        }
        assert!(matches!(decoded.events[2], WireEvent::BlockRemoved(_)));
    }
}

#[test]
fn intern_str_borrows_all_22_known_strings_and_owns_unknown_ones() {
    let known = [
        "GPU",
        "full_attention",
        "BlockStored",
        "BlockRemoved",
        "AllBlocksCleared",
        "CPU",
        "CPU_PINNED",
        "DEVICE",
        "LOCAL",
        "REMOTE",
        "sliding_window",
        "mla_attention",
        "sink_full_attention",
        "mamba",
        "CPU_TIER1",
        "CPU_TIER2",
        "DISK",
        "NVME",
        "STORAGE",
        "EXTERNAL",
        "NETWORK",
        "SHARED",
    ];
    assert_eq!(known.len(), 22);
    for &entry in &known {
        let owned = entry.to_owned();
        let interned = intern_str(&owned);
        assert!(
            matches!(interned, Cow::Borrowed(got) if got == entry),
            "expected Cow::Borrowed({entry:?}), got {interned:?}"
        );
    }

    for unknown in [
        "",
        "gpu",
        "GPU ",
        " GPU",
        "GPU|full_attention",
        "full_attention_v2",
        "CPU_TIER3",
        "UNKNOWN",
    ] {
        let interned = intern_str(unknown);
        assert!(
            matches!(&interned, Cow::Owned(got) if got == unknown),
            "expected Cow::Owned({unknown:?}), got {interned:?}"
        );
    }
}
