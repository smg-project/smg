use super::*;

#[test]
fn invalid_group_idx_is_rejected_without_dropping_ownership_or_main_blocks() {
    let sliding = |hash, group: Value| {
        with(
            with(store(&[hash], None, &[1, 2, 3, 4]), "group_idx", group),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        )
    };
    let pos_store = |hash, group: Value| {
        json!([
            "BlockStored",
            [hash],
            null,
            [1, 2, 3, 4],
            4,
            null,
            "GPU",
            null,
            null,
            group,
            "sliding_window"
        ])
    };
    let pos_remove = |hash, group: Value| json!(["BlockRemoved", [hash], "GPU", group, "LOCAL"]);

    let invalid_values = [
        json!(u32::MAX),
        json!(-1),
        json!(1_u64 << 32),
        json!(u64::MAX),
        json!("bad"),
        json!(1.5),
        json!([1]),
    ];
    let mut bad_events = Vec::new();
    for (i, bad) in invalid_values.iter().enumerate() {
        let hash = (i as i64) + 1;
        bad_events.push(sliding(hash, bad.clone()));
        bad_events.push(with(remove(&[hash]), "group_idx", bad.clone()));
        bad_events.push(pos_store(hash + 20, bad.clone()));
        bad_events.push(pos_remove(hash + 20, bad.clone()));
    }
    let bad_count = bad_events.len() as u64;

    let decoded = batch_from(one(bad_events.clone()));
    assert_eq!(decoded.events.len(), bad_events.len());
    for event in &decoded.events {
        let group = match event {
            WireEvent::BlockStored(s) => s.tail.group_idx,
            WireEvent::BlockRemoved(r) => r.tail.group_idx,
            other => panic!("expected stored/removed, got {other:?}"),
        };
        assert_eq!(group, Some(u32::MAX));
    }

    let kvcr_decoded = batch_from(one(vec![
        with(
            with(
                store(&[50], None, &[1, 2, 3, 4]),
                "group_idx",
                json!(u32::MAX),
            ),
            "ownership",
            json!("kvcr"),
        ),
        with(
            with(remove(&[50]), "group_idx", json!(-1)),
            "ownership",
            json!("KVCR"),
        ),
        with(
            with(remove(&[51]), "group_idx", json!(1_u64 << 32)),
            "ownership",
            json!("kvcr"),
        ),
        with(
            with(remove(&[52]), "group_idx", json!("bad")),
            "ownership",
            json!("kvcr"),
        ),
    ]));
    assert!(kvcr_decoded.events.iter().all(is_residency_agent_event));
    let mut kvcr_norm = Normalizer::new();
    let kvcr_out = kvcr_norm.normalize_batch(kvcr_decoded, 1, &mut 0);
    assert!(kvcr_out.events.is_empty());
    assert_eq!(
        kvcr_norm.counts().dropped(DropReason::UnsupportedOwnership),
        4
    );
    assert_eq!(kvcr_norm.counts().dropped(DropReason::Malformed), 0);

    let max_valid = u32::MAX - 1;
    let mut mixed = bad_events;
    mixed.extend([
        sliding(300, json!(max_valid)),
        with(remove(&[300]), "group_idx", json!(max_valid)),
        with(store(&[301], None, &[1, 2, 3, 4]), "group_idx", json!(null)),
        pos_store(302, json!(null)),
    ]);
    let (batches, normalizer) = normalize_all(vec![one(mixed)]);
    assert_eq!(batches[0].events.len(), 4);
    assert_eq!(stored(&batches[0].events[0]).group_idx, Some(max_valid));
    assert_eq!(removed(&batches[0].events[1]).group_idx, Some(max_valid));
    assert_eq!(stored(&batches[0].events[2]).group_idx, None);
    assert_eq!(stored(&batches[0].events[3]).group_idx, None);
    assert_eq!(
        normalizer.counts().dropped(DropReason::Malformed),
        bad_count
    );
    assert_eq!(
        (
            normalizer.counts().forwarded_stored,
            normalizer.counts().forwarded_removed
        ),
        (3, 1)
    );

    let mut live = crate::kv_state::LiveState::new();
    live.apply(&batches[0]);
    // Hash 300 was removed on lane `max_valid + 1`, hash 302 is a nameless non-main store
    // (skipped to match `Admission::GroupNameless`), leaving only main-lane hash 301.
    assert_eq!(live.blocks(), 1);

    let main_store = with(
        with(store(&[400], None, &[1, 2, 3, 4]), "group_idx", json!(0)),
        "cache_salt",
        json!("tenant-main"),
    );
    let child_store = with(
        store(&[401], Some(400), &[5, 6, 7, 8]),
        "group_idx",
        json!(0),
    );
    let (preserve_batches, preserve_norm) = normalize_all(vec![
        one(vec![main_store]),
        one(vec![
            with(remove(&[400]), "group_idx", json!(-1)),
            with(remove(&[400]), "group_idx", json!(1_u64 << 32)),
            with(remove(&[400]), "group_idx", json!(u32::MAX)),
            with(remove(&[400]), "group_idx", json!("bad")),
            pos_remove(400, json!(-1)),
            pos_remove(400, json!(1_u64 << 32)),
            pos_remove(400, json!(u32::MAX)),
        ]),
        one(vec![child_store]),
    ]);
    assert!(preserve_batches[1].events.is_empty());
    assert_eq!(preserve_norm.counts().dropped(DropReason::Malformed), 7);
    assert_eq!(preserve_norm.counts().forwarded_removed, 0);
    assert_eq!(
        stored(&preserve_batches[2].events[0]).cache_salt.as_deref(),
        Some("tenant-main")
    );
    let mut main_live = crate::kv_state::LiveState::new();
    main_live.apply(&preserve_batches[0]);
    main_live.apply(&preserve_batches[1]);
    assert_eq!(main_live.blocks(), 1);
    main_live.apply(&preserve_batches[2]);
    assert_eq!(main_live.blocks(), 2);

    let wire_store = |hash, group, kind| {
        WireEvent::BlockStored(WireStored {
            block_hashes: vec![BlockHash(hash)],
            parent_block_hash: None,
            token_ids: WireTokens::Ids(vec![1, 2, 3, 4]),
            block_size: 4,
            lora_id: None,
            lora_name: None,
            cache_salt: None,
            extra_keys: None,
            tail: EventTail {
                group_idx: Some(group),
                kv_cache_spec_kind: Some(Cow::Borrowed(kind)),
                ..EventTail::default()
            },
        })
    };
    let mut direct = Normalizer::new();
    let direct_batch = WireBatch {
        ts: 1_700_000_000.5,
        dp_rank: Some(0),
        events: vec![
            wire_store(10, u32::MAX, "full_attention"),
            wire_store(11, 1, "sliding_window"),
        ],
    };
    let mut event_id = 0;
    let out = direct.normalize_batch(direct_batch, 1, &mut event_id);
    assert_eq!(out.events.len(), 1);
    assert_eq!(
        (
            direct.counts().dropped(DropReason::Malformed),
            direct.counts().window_only_stores,
            direct.counts().group_stores,
        ),
        (1, 1, 0)
    );
    let err = direct
        .normalize(
            WireEvent::BlockRemoved(WireRemoved {
                block_hashes: vec![BlockHash(11)],
                tail: EventTail {
                    group_idx: Some(u32::MAX),
                    ..EventTail::default()
                },
            }),
            Some(0),
            99,
        )
        .unwrap_err();
    assert_eq!(err, DropReason::Malformed);
    assert_eq!(direct.counts().dropped(DropReason::Malformed), 2);
}

#[test]
fn out_of_range_multimodal_offsets_stay_opaque_and_unverifiable() {
    use rmpv::Value as V;

    use crate::engine_hash::{vllm_block, vllm_event_int};

    let (max_signed, over_one, over_max) = (i64::MAX as u64, i64::MAX as u64 + 1, u64::MAX);
    let tokens = || V::Array(vec![V::from(1), V::from(2), V::from(3), V::from(4)]);
    let map_store = |hash: i64, keys: V| {
        V::Map(vec![
            (V::from("type"), V::from("BlockStored")),
            (V::from("block_hashes"), V::Array(vec![V::from(hash)])),
            (V::from("token_ids"), tokens()),
            (V::from("block_size"), V::from(4)),
            (V::from("extra_keys"), keys),
        ])
    };
    let keys = V::Array(vec![V::Array(vec![
        V::Array(vec![V::from("mm-max"), V::from(max_signed)]),
        V::Array(vec![V::from("mm-over-1"), V::from(over_one)]),
        V::Array(vec![V::from("mm-over-2"), V::from(over_max)]),
    ])]);
    let pos_event = V::Array(vec![
        V::from("BlockStored"),
        V::Array(vec![V::from(1)]),
        V::Nil,
        tokens(),
        V::from(4),
        V::Nil,
        V::Nil,
        V::Nil,
        keys.clone(),
    ]);
    let decoded = mp_batch(vec![map_store(1, keys), pos_event]);
    assert_eq!(decoded.events[0], decoded.events[1]);
    let WireEvent::BlockStored(ref s) = decoded.events[0] else {
        panic!("expected BlockStored");
    };
    assert_eq!(
        s.extra_keys,
        Some(vec![Some(vec![
            ExtraKey::Multimodal {
                identifier: "mm-max".into(),
                offset: i64::MAX,
            },
            ExtraKey::Opaque,
            ExtraKey::Opaque,
        ])])
    );

    let max_digest = vllm_block(
        None,
        &[1, 2, 3, 4],
        Some(&[VllmExtraKey::Mm {
            identifier: "mm-max".into(),
            offset: i64::MAX,
        }]),
    );
    let max_hash = vllm_event_int(&max_digest);
    let mm_key = |offset: u64| {
        V::Array(vec![V::Array(vec![V::Array(vec![
            V::from("mm-max"),
            V::from(offset),
        ])])])
    };
    let wire = mp_batch(vec![
        map_store(max_hash, mm_key(max_signed)),
        map_store(max_hash + 1, mm_key(over_one)),
        map_store(max_hash + 2, mm_key(over_max)),
    ]);
    let mut normalizer = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let out = normalizer.normalize_batch(wire, 1, &mut 0);
    assert_eq!(out.events.len(), 3);
    assert_eq!(
        stored(&out.events[0]).blocks[0].extra_keys,
        vec![common::KvBlockExtraKey {
            key: Some(kv_block_extra_key::Key::Multimodal(
                common::KvMultimodalKey {
                    identifier: "mm-max".into(),
                    offset: i64::MAX,
                }
            )),
        }]
    );
    assert!(stored(&out.events[1]).blocks[0].extra_keys.is_empty());
    assert!(stored(&out.events[2]).blocks[0].extra_keys.is_empty());
    let counts = normalizer.counts();
    assert_eq!(
        (
            counts.hash_checked,
            counts.hash_mismatch,
            counts.hash_unverifiable
        ),
        (1, 0, 2)
    );
}

#[test]
fn counts_debug_formats_nonzero_drop_reasons_by_name() {
    let empty = format!("{:?}", Counts::default());
    assert!(
        empty.starts_with("Counts { forwarded_stored: 0,"),
        "{empty}"
    );
    assert!(empty.ends_with(", dropped: {} }"), "{empty}");
    for reason in DropReason::ALL {
        assert!(!empty.contains(reason.as_str()), "{empty}");
    }

    let mut counts = Counts {
        forwarded_stored: 1,
        forwarded_removed: 2,
        forwarded_cleared: 3,
        duplicate_stores: 4,
        bigram_stores: 5,
        hash_checked: 6,
        hash_mismatch: 7,
        hash_unverifiable: 8,
        window_only_stores: 9,
        tail_aligned_stores: 10,
        group_stores: 11,
        group_removals: 12,
        dropped: [0; DropReason::ALL.len()],
    };
    counts.dropped[DropReason::UnknownMedium as usize] = 3;
    counts.dropped[DropReason::Malformed as usize] = 7;

    let rendered = format!("{counts:?}");
    assert_eq!(
        rendered,
        "Counts { forwarded_stored: 1, forwarded_removed: 2, forwarded_cleared: 3, \
         duplicate_stores: 4, bigram_stores: 5, hash_checked: 6, hash_mismatch: 7, \
         hash_unverifiable: 8, window_only_stores: 9, tail_aligned_stores: 10, \
         group_stores: 11, group_removals: 12, \
         dropped: {\"unknown_medium\": 3, \"malformed\": 7} }"
    );
    for reason in DropReason::ALL
        .into_iter()
        .filter(|r| !matches!(r, DropReason::UnknownMedium | DropReason::Malformed))
    {
        assert!(!rendered.contains(reason.as_str()), "{rendered}");
    }

    let mut all = Counts::default();
    for (idx, reason) in DropReason::ALL.into_iter().enumerate() {
        all.dropped[reason as usize] = idx as u64 + 1;
    }
    let rendered_all = format!("{all:?}");
    assert!(
        rendered_all.ends_with(
            "dropped: {\"unknown_type\": 1, \"unsupported_ownership\": 2, \
             \"non_local_locality\": 3, \"unknown_medium\": 4, \"non_main_attention_group\": 5, \
             \"unaligned_blocks\": 6, \"self_referencing_hashes\": 7, \"placeholder\": 8, \
             \"malformed\": 9, \"dropped_parent\": 10, \"suppressed_copy\": 11} }"
        ),
        "{rendered_all}"
    );
}
