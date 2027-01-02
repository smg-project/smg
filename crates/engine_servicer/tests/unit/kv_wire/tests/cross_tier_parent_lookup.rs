use super::*;
use crate::engine_hash::{
    sglang_chain, sglang_salt_seed, vllm_block, vllm_chain, vllm_event_int, VllmExtraKey,
};

fn store_on(medium: &str, hashes: &[i64], parent: Option<i64>, tokens: &[u32]) -> Value {
    with(store(hashes, parent, tokens), "medium", json!(medium))
}

fn remove_on(medium: &str, hashes: &[i64]) -> Value {
    with(remove(hashes), "medium", json!(medium))
}

fn batch_rank(rank: i32, events: Vec<Value>) -> Value {
    json!([1.0, events, rank])
}

fn ns_of(ev: &common::KvCacheEvent) -> (Option<&str>, Option<&str>) {
    let s = stored(ev);
    (s.lora_name.as_deref(), s.cache_salt.as_deref())
}

#[test]
fn gpu_to_cpu_to_disk_inherits_lora_salt_and_lora_plus_salt() {
    let (out, _) = normalize_all(vec![
        one(vec![
            with(
                store_on("GPU", &[100], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["salt-a"]]),
            ),
            store_on("CPU", &[101], Some(100), &[5, 6, 7, 8]),
            store_on("DISK", &[102], Some(101), &[9, 10, 11, 12]),
            remove_on("GPU", &[100]),
            store_on("GPU", &[103], Some(101), &[13, 14, 15, 16]),
            with(
                store_on("GPU", &[200], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-a"),
            ),
            store_on("CPU", &[201], Some(200), &[5, 6, 7, 8]),
            store_on("DISK", &[202], Some(201), &[9, 10, 11, 12]),
            with(
                with(
                    store_on("GPU", &[300], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter-b"),
                ),
                "cache_salt",
                json!("salt-b"),
            ),
            store_on("CPU", &[301], Some(300), &[5, 6, 7, 8]),
            store_on("DISK", &[302], Some(301), &[9, 10, 11, 12]),
        ]),
        batch_rank(1, vec![store_on("CPU", &[104], Some(101), &[1, 2, 3, 4])]),
    ]);
    assert_eq!(ns_of(&out[0].events[1]), (None, Some("salt-a")));
    assert_eq!(ns_of(&out[0].events[2]), (None, Some("salt-a")));
    assert_eq!(ns_of(&out[0].events[4]), (None, Some("salt-a")));
    assert_eq!(ns_of(&out[0].events[6]), (Some("adapter-a"), None));
    assert_eq!(ns_of(&out[0].events[7]), (Some("adapter-a"), None));
    assert_eq!(
        ns_of(&out[0].events[9]),
        (Some("adapter-b"), Some("salt-b"))
    );
    assert_eq!(
        ns_of(&out[0].events[10]),
        (Some("adapter-b"), Some("salt-b"))
    );
    assert_eq!(out[1].dp_rank, Some(1));
    assert_eq!(ns_of(&out[1].events[0]), (None, None));
}

#[test]
fn conflicting_live_peers_stay_unresolved_while_agreeing_peers_inherit() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[400], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt-a"),
        ),
        with(
            store_on("DISK", &[400], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt-b"),
        ),
        store_on("CPU", &[401], Some(400), &[5, 6, 7, 8]),
        with(
            store_on("GPU", &[401], None, &[5, 6, 7, 8]),
            "cache_salt",
            json!("salt-g"),
        ),
        store_on("CPU", &[402], Some(401), &[9, 10, 11, 12]),
        with(
            store_on("GPU", &[410], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt-x"),
        ),
        store_on("DISK", &[410], None, &[1, 2, 3, 4]),
        store_on("CPU", &[411], Some(410), &[5, 6, 7, 8]),
        with(
            with(
                store_on("GPU", &[420], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        with(
            with(
                store_on("DISK", &[420], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        store_on("CPU", &[421], Some(420), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(ns_of(&out[0].events[2]), (None, None));
    assert_eq!(ns_of(&out[0].events[4]), (None, Some("salt-g")));
    assert_eq!(ns_of(&out[0].events[7]), (None, None));
    assert_eq!(ns_of(&out[0].events[10]), (Some("adapter"), Some("tenant")));
}

#[test]
fn same_tier_resolved_unsalted_parent_beats_salted_peer() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[500], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("dev-only-salt"),
        ),
        store_on("CPU", &[500], None, &[1, 2, 3, 4]),
        store_on("CPU", &[501], Some(500), &[5, 6, 7, 8]),
        store_on("CPU", &[500], Some(9500), &[1, 2, 3, 4]),
        store_on("CPU", &[502], Some(500), &[9, 10, 11, 12]),
    ])]);
    assert_eq!(ns_of(&out[0].events[2]), (None, None));
    assert_eq!(ns_of(&out[0].events[3]), (None, None));
    assert_eq!(ns_of(&out[0].events[4]), (None, None));
}

#[test]
fn inferred_root_disambiguated_by_agreed_live_peer_without_mutating_peer() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[600], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        with(
            with(
                store_on("CPU", &[600], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        store_on("GPU", &[601], Some(600), &[5, 6, 7, 8]),
        with(
            store_on("GPU", &[602], Some(600), &[9, 10, 11, 12]),
            "cache_salt",
            json!("tenant"),
        ),
        with(
            store_on("GPU", &[603], Some(600), &[13, 14, 15, 16]),
            "cache_salt",
            json!("override"),
        ),
        store_on("DISK", &[604], Some(600), &[17, 18, 19, 20]),
        with(
            with(
                store_on("DISK", &[600], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("other"),
            ),
            "cache_salt",
            json!("other-salt"),
        ),
        store_on("GPU", &[605], Some(600), &[21, 22, 23, 24]),
        remove_on("DISK", &[600]),
        remove_on("CPU", &[600]),
        store_on("GPU", &[606], Some(600), &[25, 26, 27, 28]),
    ])]);
    assert_eq!(ns_of(&out[0].events[2]), (Some("adapter"), Some("tenant")));
    assert_eq!(ns_of(&out[0].events[3]), (Some("adapter"), Some("tenant")));
    assert_eq!(ns_of(&out[0].events[4]), (None, Some("override")));
    assert_eq!(ns_of(&out[0].events[5]), (Some("adapter"), Some("tenant")));
    assert_eq!(ns_of(&out[0].events[7]), (None, Some("adapter")));
    assert_eq!(ns_of(&out[0].events[10]), (None, Some("adapter")));
}

#[test]
fn gap_unsalted_none_marker_blocks_stale_gap_salt_on_single_and_multi_tier_ranks() {
    let mut single = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut single,
        one(vec![
            with(
                store_on("GPU", &[700], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("stale-gpu-salt"),
            ),
            store_on("GPU", &[701], Some(700), &[5, 6, 7, 8]),
            store_on("GPU", &[700], None, &[1, 2, 3, 4]),
        ]),
        0,
        &mut id,
    );
    assert_eq!(single.ranks[&0].tiers.len(), 1);
    single.clear_gap_blocks(Some(0));
    let s1 = normalize(
        &mut single,
        one(vec![
            store_on("CPU", &[701], Some(700), &[5, 6, 7, 8]),
            store_on("CPU", &[702], Some(701), &[9, 10, 11, 12]),
        ]),
        5,
        &mut id,
    );
    assert_eq!(ns_of(&s1.events[0]), (None, None));
    assert_eq!(ns_of(&s1.events[1]), (None, None));

    let mut multi = Normalizer::new();
    let _ = normalize(
        &mut multi,
        one(vec![
            with(
                store_on("GPU", &[710], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("old-salt"),
            ),
            with(
                store_on("GPU", &[720], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("gap-s"),
            ),
            with(
                store_on("GPU", &[730], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("gap-a"),
            ),
            with(
                store_on("DISK", &[730], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("gap-b"),
            ),
        ]),
        0,
        &mut id,
    );
    multi.clear_gap_blocks(Some(0));
    let b1 = normalize(
        &mut multi,
        one(vec![
            store_on("CPU", &[710], None, &[1, 2, 3, 4]),
            store_on("CPU", &[721], Some(720), &[5, 6, 7, 8]),
            store_on("CPU", &[731], Some(730), &[5, 6, 7, 8]),
        ]),
        5,
        &mut id,
    );
    assert_eq!(ns_of(&b1.events[1]), (None, Some("gap-s")));
    assert_eq!(ns_of(&b1.events[2]), (None, None));
    multi.clear_gap_blocks(Some(0));
    let b2 = normalize(
        &mut multi,
        one(vec![store_on("GPU", &[711], Some(710), &[5, 6, 7, 8])]),
        10,
        &mut id,
    );
    assert_eq!(ns_of(&b2.events[0]), (None, None));
}

#[test]
fn unsalted_ranks_leave_gap_namespaces_empty_after_clear_gap_blocks() {
    let mut single = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut single,
        one(vec![
            store_on("GPU", &[800], None, &[1, 2, 3, 4]),
            store_on("GPU", &[801], Some(800), &[5, 6, 7, 8]),
        ]),
        0,
        &mut id,
    );
    single.clear_gap_blocks(Some(0));
    assert!(single.ranks[&0].tiers.is_empty());

    let mut multi = Normalizer::new();
    let _ = normalize(
        &mut multi,
        one(vec![
            store_on("GPU", &[810], None, &[1, 2, 3, 4]),
            store_on("CPU", &[811], Some(810), &[5, 6, 7, 8]),
            store_on("DISK", &[812], Some(811), &[9, 10, 11, 12]),
        ]),
        0,
        &mut id,
    );
    multi.clear_gap_blocks(Some(0));
    assert!(multi.ranks[&0].tiers.is_empty());
}

#[test]
fn cross_tier_parent_digest_verifies_offload_promotion_and_prefers_verified_peer() {
    let tokens: Vec<u32> = (1..=16).collect();
    let keys0 = [VllmExtraKey::CacheSalt("tenant-vllm".to_owned())];
    let d0 = vllm_block(None, &tokens[0..4], Some(&keys0));
    let h0 = vllm_event_int(&d0);
    let tail = vllm_chain(&tokens[4..], 4, Some(&d0));
    let (h1, h2, h3) = (tail[0].1, tail[1].1, tail[2].1);

    let mut vllm = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let mut id = 0;
    let v0 = normalize(
        &mut vllm,
        one(vec![
            with(
                store_on("GPU", &[h0], None, &tokens[0..4]),
                "extra_keys",
                json!([["tenant-vllm"]]),
            ),
            store_on("CPU", &[h1], Some(h0), &tokens[4..8]),
            remove_on("GPU", &[h0]),
            store_on("GPU", &[h2], Some(h1), &tokens[8..12]),
            store_on("DISK", &[h3], Some(h2), &tokens[12..16]),
        ]),
        0,
        &mut id,
    );
    assert_eq!(ns_of(&v0.events[1]), (None, Some("tenant-vllm")));
    assert_eq!(ns_of(&v0.events[3]), (None, Some("tenant-vllm")));
    assert_eq!(ns_of(&v0.events[4]), (None, Some("tenant-vllm")));
    assert_eq!(
        (
            vllm.counts().hash_checked,
            vllm.counts().hash_mismatch,
            vllm.counts().hash_unverifiable
        ),
        (4, 0, 0)
    );

    let sg_tokens: Vec<u32> = (21..=32).collect();
    let sg_chain = sglang_chain(&sg_tokens, 4, Some(&sglang_salt_seed("sg-salt")));
    let (s0, s1, s2) = (sg_chain[0].1, sg_chain[1].1, sg_chain[2].1);
    let mut sg = Normalizer::with_hash_check(EngineHash::Sglang);
    let _ = normalize(
        &mut sg,
        one(vec![
            with(
                store_on("GPU", &[s0], None, &sg_tokens[0..4]),
                "cache_salt",
                json!("sg-salt"),
            ),
            store_on("CPU", &[s1], Some(s0), &sg_tokens[4..8]),
        ]),
        0,
        &mut id,
    );
    sg.clear_gap_blocks(Some(0));
    let _ = normalize(
        &mut sg,
        one(vec![store_on("DISK", &[s2], Some(s1), &sg_tokens[8..12])]),
        5,
        &mut id,
    );
    assert_eq!(
        (
            sg.counts().hash_checked,
            sg.counts().hash_mismatch,
            sg.counts().hash_unverifiable
        ),
        (3, 0, 0)
    );

    let mut mismatch = Normalizer::with_hash_check(EngineHash::Sglang);
    let _ = normalize(
        &mut mismatch,
        one(vec![
            store_on("GPU", &[s0], None, &[99, 99, 99, 99]),
            with(
                store_on("DISK", &[s0], None, &sg_tokens[0..4]),
                "cache_salt",
                json!("sg-salt"),
            ),
            store_on("CPU", &[s1], Some(s0), &sg_tokens[4..8]),
        ]),
        0,
        &mut id,
    );
    assert_eq!(
        (
            mismatch.counts().hash_checked,
            mismatch.counts().hash_mismatch,
            mismatch.counts().hash_unverifiable
        ),
        (3, 1, 0)
    );

    let mut unv = Normalizer::with_hash_check(EngineHash::Sglang);
    let _ = normalize(
        &mut unv,
        one(vec![
            with(
                store_on("GPU", &[s0, s1], None, &sg_tokens[0..8]),
                "cache_salt",
                json!("sg-salt"),
            ),
            remove_on("GPU", &[s0]),
            store_on("CPU", &[s1], Some(s0), &sg_tokens[4..8]),
            store_on("CPU", &[s2], Some(s1), &sg_tokens[8..12]),
        ]),
        0,
        &mut id,
    );
    assert_eq!(
        (
            unv.counts().hash_checked,
            unv.counts().hash_mismatch,
            unv.counts().hash_unverifiable
        ),
        (3, 0, 1)
    );
}

#[test]
fn gap_unsalted_markers_never_evict_salted_gap_namespaces_or_keep_has_namespaces_set() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![with(
            store_on("GPU", &[1], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("tenant-a"),
        )]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let mut unsalted = Vec::with_capacity(GAP_PARENT_CAP);
    for i in 0..GAP_PARENT_CAP as i64 {
        unsalted.push(store_on("GPU", &[10_000 + i], None, &[1, 2, 3, 4]));
    }
    let _ = normalize(&mut n, one(unsalted), 1, &mut id);
    n.clear_gap_blocks(Some(0));
    let out = normalize(
        &mut n,
        one(vec![store_on("GPU", &[2], Some(1), &[5, 6, 7, 8])]),
        2,
        &mut id,
    );
    assert_eq!(ns_of(&out.events[0]), (None, Some("tenant-a")));

    let _ = normalize(
        &mut n,
        one(vec![remove_on("GPU", &[1]), remove_on("GPU", &[2])]),
        3,
        &mut id,
    );
    assert!(!n.ranks[&0].tiers.values().any(TierState::has_namespaces));
    n.clear_gap_blocks(Some(0));
    assert!(n.ranks[&0].tiers.is_empty());
}

#[test]
fn unresolved_local_partial_upgrades_from_compatible_live_peer_and_keeps_local_on_conflict() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("CPU", &[1000], Some(9000), &[1, 2, 3, 4]),
            "lora_name",
            json!("adapter"),
        ),
        with(
            with(
                store_on("GPU", &[1000], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("salt-s"),
        ),
        store_on("CPU", &[1001], Some(1000), &[5, 6, 7, 8]),
        with(
            store_on("CPU", &[1010], Some(9010), &[1, 2, 3, 4]),
            "lora_name",
            json!("adapter-a"),
        ),
        with(
            with(
                store_on("GPU", &[1010], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-b"),
            ),
            "cache_salt",
            json!("salt-b"),
        ),
        store_on("CPU", &[1011], Some(1010), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(ns_of(&out[0].events[2]), (Some("adapter"), Some("salt-s")));
    assert_eq!(ns_of(&out[0].events[5]), (Some("adapter-a"), None));
}

#[test]
fn compatible_unresolved_duplicate_does_not_demote_resolved_live_copy() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[1020, 1021], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            "cache_salt",
            json!("salt-s"),
        ),
        remove_on("GPU", &[1020]),
        with(
            store_on("GPU", &[1021], Some(1020), &[5, 6, 7, 8]),
            "cache_salt",
            json!("salt-s"),
        ),
        store_on("CPU", &[1022], Some(1021), &[9, 10, 11, 12]),
        with(
            with(
                store_on("GPU", &[1025, 1026], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("salt-t"),
        ),
        remove_on("GPU", &[1025]),
        with(
            store_on("GPU", &[1026], Some(1025), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter"),
        ),
        store_on("CPU", &[1027], Some(1026), &[9, 10, 11, 12]),
    ])]);
    assert_eq!(ns_of(&out[0].events[3]), (None, Some("salt-s")));
    assert_eq!(ns_of(&out[0].events[7]), (Some("adapter"), Some("salt-t")));
}

#[test]
fn gap_peer_agreement_ignores_unresolved_gap_entries() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![
            with(
                with(
                    store_on("GPU", &[1030], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("salt-s"),
            ),
            with(
                store_on("DISK", &[1030], Some(9030), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter"),
            ),
        ]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let out = normalize(
        &mut n,
        one(vec![
            store_on("CPU", &[1031], Some(1030), &[5, 6, 7, 8]),
            store_on("DISK", &[1032], Some(1030), &[9, 10, 11, 12]),
        ]),
        5,
        &mut id,
    );
    assert_eq!(ns_of(&out.events[0]), (Some("adapter"), Some("salt-s")));
    assert_eq!(ns_of(&out.events[1]), (Some("adapter"), Some("salt-s")));

    let mut solo = Normalizer::new();
    let _ = normalize(
        &mut solo,
        one(vec![with(
            store_on("DISK", &[1035], Some(9035), &[1, 2, 3, 4]),
            "lora_name",
            json!("adapter"),
        )]),
        0,
        &mut id,
    );
    solo.clear_gap_blocks(Some(0));
    let solo_out = normalize(
        &mut solo,
        one(vec![store_on("DISK", &[1036], Some(1035), &[5, 6, 7, 8])]),
        5,
        &mut id,
    );
    assert_eq!(ns_of(&solo_out.events[0]), (Some("adapter"), None));
}

#[test]
fn compatible_inferred_replay_preserves_peer_explicit_gap_namespace() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![with(
            store_on("GPU", &[1040], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt-e"),
        )]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let out = normalize(
        &mut n,
        one(vec![
            with(
                store_on("CPU", &[1040], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["salt-e"]]),
            ),
            remove_on("CPU", &[1040]),
            store_on("GPU", &[1041], Some(1040), &[5, 6, 7, 8]),
        ]),
        5,
        &mut id,
    );
    assert_eq!(ns_of(&out.events[2]), (None, Some("salt-e")));
}

#[test]
fn tail_aligned_parentless_window_store_does_not_erase_peer_gap_salt() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![with(
            with(window(&[1050], None, &[1, 2, 3, 4]), "medium", json!("GPU")),
            "cache_salt",
            json!("salt-w"),
        )]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let sparse_window = with(
        window(&[1050], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
        "medium",
        json!("CPU"),
    );
    let out = normalize(
        &mut n,
        one(vec![
            sparse_window,
            with(
                window(&[1051], Some(1050), &[9, 10, 11, 12]),
                "medium",
                json!("GPU"),
            ),
            with(
                window(&[1052], Some(1050), &[13, 14, 15, 16]),
                "medium",
                json!("CPU"),
            ),
        ]),
        5,
        &mut id,
    );
    assert_eq!(n.counts().tail_aligned_stores, 1);
    assert_eq!(ns_of(&out.events[1]), (None, Some("salt-w")));
    assert_eq!(ns_of(&out.events[2]), (None, Some("salt-w")));
}

#[test]
fn parent_digest_prefers_valid_gap_digest_over_mismatched_live_peer_digest() {
    let tokens: Vec<u32> = (41..=48).collect();
    let chain = sglang_chain(&tokens, 4, Some(&sglang_salt_seed("gap-dig")));
    let (s0, s1) = (chain[0].1, chain[1].1);
    let mut n = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![with(
            store_on("GPU", &[s0], None, &tokens[0..4]),
            "cache_salt",
            json!("gap-dig"),
        )]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let _ = normalize(
        &mut n,
        one(vec![
            store_on("CPU", &[s0], None, &[99, 99, 99, 99]),
            store_on("GPU", &[s1], Some(s0), &tokens[4..8]),
        ]),
        5,
        &mut id,
    );
    assert_eq!(
        (
            n.counts().hash_checked,
            n.counts().hash_mismatch,
            n.counts().hash_unverifiable
        ),
        (3, 1, 0)
    );
}

#[test]
fn explicit_salt_matching_lora_name_does_not_treat_explicit_peer_as_inferred() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("CPU", &[1100], Some(9100), &[1, 2, 3, 4]),
            "lora_name",
            json!("X"),
        ),
        with(
            with(
                store_on("GPU", &[1100], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("Y"),
            ),
            "cache_salt",
            json!("X"),
        ),
        store_on("CPU", &[1101], Some(1100), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(ns_of(&out[0].events[2]), (Some("X"), None));
}

#[test]
fn explicit_partial_disambiguates_inferred_record_on_duplicate_replay_and_cross_tier_lookup() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[1110, 1111], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            "extra_keys",
            json!([["L"], ["L"]]),
        ),
        remove_on("GPU", &[1110]),
        with(
            store_on("GPU", &[1111], Some(1110), &[5, 6, 7, 8]),
            "lora_name",
            json!("L"),
        ),
        store_on("GPU", &[1112], Some(1111), &[9, 10, 11, 12]),
        store_on("CPU", &[1113], Some(1111), &[13, 14, 15, 16]),
        with(
            store_on("GPU", &[1120, 1121], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            "extra_keys",
            json!([["L", "S"], ["L", "S"]]),
        ),
        remove_on("GPU", &[1120]),
        with(
            store_on("GPU", &[1121], Some(1120), &[5, 6, 7, 8]),
            "lora_name",
            json!("L"),
        ),
        store_on("GPU", &[1122], Some(1121), &[9, 10, 11, 12]),
        store_on("CPU", &[1123], Some(1121), &[13, 14, 15, 16]),
        with(
            store_on("GPU", &[1130], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["L"]]),
        ),
        with(
            store_on("CPU", &[1130], Some(9130), &[1, 2, 3, 4]),
            "lora_name",
            json!("L"),
        ),
        store_on("CPU", &[1131], Some(1130), &[5, 6, 7, 8]),
        with(
            store_on("GPU", &[1140], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["L", "S"]]),
        ),
        with(
            store_on("CPU", &[1140], Some(9140), &[1, 2, 3, 4]),
            "lora_name",
            json!("L"),
        ),
        store_on("CPU", &[1141], Some(1140), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(ns_of(&out[0].events[3]), (Some("L"), None));
    assert_eq!(ns_of(&out[0].events[4]), (Some("L"), None));
    assert_eq!(ns_of(&out[0].events[8]), (Some("L"), Some("S")));
    assert_eq!(ns_of(&out[0].events[9]), (Some("L"), Some("S")));
    assert_eq!(ns_of(&out[0].events[12]), (Some("L"), None));
    assert_eq!(ns_of(&out[0].events[15]), (Some("L"), Some("S")));
}

#[test]
fn unresolved_local_live_partial_falls_back_to_resolved_peer_gap_namespace() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![
            with(
                with(
                    store_on("GPU", &[1150, 1151], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
                    "lora_name",
                    json!("L"),
                ),
                "cache_salt",
                json!("S"),
            ),
            remove_on("GPU", &[1150]),
        ]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let out = normalize(
        &mut n,
        one(vec![
            with(
                store_on("CPU", &[1151], Some(1150), &[5, 6, 7, 8]),
                "lora_name",
                json!("L"),
            ),
            store_on("CPU", &[1152], Some(1151), &[9, 10, 11, 12]),
        ]),
        5,
        &mut id,
    );
    assert_eq!(ns_of(&out.events[1]), (Some("L"), Some("S")));
}

#[test]
fn local_inferred_gap_entry_disambiguates_against_explicit_peer_gap_entry() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![
            with(
                store_on("GPU", &[1160], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["L", "S"]]),
            ),
            with(
                with(
                    store_on("CPU", &[1160], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("L"),
                ),
                "cache_salt",
                json!("S"),
            ),
        ]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let out = normalize(
        &mut n,
        one(vec![
            store_on("GPU", &[1161], Some(1160), &[5, 6, 7, 8]),
            with(
                store_on("GPU", &[1162], Some(1160), &[9, 10, 11, 12]),
                "cache_salt",
                json!("override"),
            ),
        ]),
        5,
        &mut id,
    );
    assert_eq!(ns_of(&out.events[0]), (Some("L"), Some("S")));
    assert_eq!(ns_of(&out.events[1]), (None, Some("override")));
}

#[test]
fn unresolved_nameless_parent_propagates_unresolved_status_to_main_child() {
    let nameless_b = with(
        with(
            with(
                store_on("CPU", &[1171], Some(1170), &[5, 6, 7, 8]),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        ),
        "lora_name",
        json!("L"),
    );
    let (out, _) = normalize_all(vec![one(vec![
        nameless_b,
        store_on("CPU", &[1172], Some(1171), &[9, 10, 11, 12]),
        with(
            with(
                store_on(
                    "GPU",
                    &[1170, 1171, 1172],
                    None,
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                ),
                "lora_name",
                json!("L"),
            ),
            "cache_salt",
            json!("S"),
        ),
        store_on("DISK", &[1173], Some(1172), &[13, 14, 15, 16]),
    ])]);
    assert_eq!(ns_of(&out[0].events[1]), (Some("L"), None));
    assert_eq!(ns_of(&out[0].events[3]), (Some("L"), Some("S")));
}

#[test]
fn parent_digest_prefers_valid_nameless_digest_over_mismatched_live_peer_digest() {
    let tokens: Vec<u32> = (51..=58).collect();
    let chain = sglang_chain(&tokens, 4, None);
    let (s0, s1) = (chain[0].1, chain[1].1);
    let nameless_root = with(
        with(
            store_on("GPU", &[s0], None, &tokens[0..4]),
            "group_idx",
            Value::Null,
        ),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    );
    let mut n = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![
            nameless_root,
            store_on("CPU", &[s0], None, &[99, 99, 99, 99]),
            store_on("GPU", &[s1], Some(s0), &tokens[4..8]),
        ]),
        0,
        &mut id,
    );
    assert_eq!(
        (
            n.counts().hash_checked,
            n.counts().hash_mismatch,
            n.counts().hash_unverifiable
        ),
        (3, 1, 0)
    );
}

#[test]
fn live_inferred_peer_disambiguates_against_explicit_gap_record() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![with(
            with(
                store_on("GPU", &[1200], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("L"),
            ),
            "cache_salt",
            json!("S"),
        )]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let out = normalize(
        &mut n,
        one(vec![
            with(
                store_on("CPU", &[1200], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["L", "S"]]),
            ),
            store_on("GPU", &[1201], Some(1200), &[5, 6, 7, 8]),
            store_on("DISK", &[1202], Some(1200), &[9, 10, 11, 12]),
            store_on("CPU", &[1203], Some(1200), &[13, 14, 15, 16]),
            with(
                store_on("GPU", &[1204], Some(1200), &[17, 18, 19, 20]),
                "cache_salt",
                json!("override"),
            ),
        ]),
        5,
        &mut id,
    );
    assert_eq!(ns_of(&out.events[1]), (Some("L"), Some("S")));
    assert_eq!(ns_of(&out.events[2]), (Some("L"), Some("S")));
    assert_eq!(ns_of(&out.events[3]), (Some("L"), Some("S")));
    assert_eq!(ns_of(&out.events[4]), (None, Some("override")));
}

#[test]
fn tail_aligned_sparse_window_store_counts_unverifiable_not_mismatch() {
    let tokens: Vec<u32> = (1..=12).collect();
    let chain = vllm_chain(&tokens, 4, None);
    let (h_a, h_c) = (chain[0].1, chain[2].1);
    let mut n = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![
            with(window(&[h_a], None, &tokens[0..4]), "medium", json!("GPU")),
            with(
                window(&[h_c], Some(h_a), &tokens[4..12]),
                "medium",
                json!("CPU"),
            ),
        ]),
        0,
        &mut id,
    );
    assert_eq!(n.counts().tail_aligned_stores, 1);
    assert_eq!(
        (
            n.counts().hash_checked,
            n.counts().hash_mismatch,
            n.counts().hash_unverifiable
        ),
        (1, 0, 1)
    );
}

#[test]
fn resolved_inferred_replay_upgrades_existing_unresolved_explicit_partial() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[1211], Some(1210), &[5, 6, 7, 8]),
            "lora_name",
            json!("L"),
        ),
        with(
            store_on("GPU", &[1210, 1211], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
            "extra_keys",
            json!([["L", "S"], ["L"]]),
        ),
        store_on("CPU", &[1212], Some(1211), &[9, 10, 11, 12]),
    ])]);
    assert_eq!(ns_of(&out[0].events[2]), (Some("L"), Some("S")));
}

#[test]
fn multi_block_unresolved_replay_carries_recovered_resolved_namespace_to_new_tail_blocks() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            with(
                store_on("GPU", &[1220, 1221], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
                "lora_name",
                json!("L"),
            ),
            "cache_salt",
            json!("S"),
        ),
        remove_on("GPU", &[1220]),
        with(
            store_on(
                "GPU",
                &[1221, 1222],
                Some(1220),
                &[5, 6, 7, 8, 9, 10, 11, 12],
            ),
            "lora_name",
            json!("L"),
        ),
        store_on("CPU", &[1223], Some(1222), &[13, 14, 15, 16]),
        with(
            with(
                store_on("GPU", &[1231], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("L"),
            ),
            "cache_salt",
            json!("S1"),
        ),
        with(
            with(
                store_on("GPU", &[1232], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("L"),
            ),
            "cache_salt",
            json!("S2"),
        ),
        with(
            store_on(
                "GPU",
                &[1231, 1232, 1233],
                Some(1230),
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            ),
            "lora_name",
            json!("L"),
        ),
        store_on("CPU", &[1234], Some(1231), &[13, 14, 15, 16]),
        store_on("CPU", &[1235], Some(1232), &[17, 18, 19, 20]),
        store_on("CPU", &[1236], Some(1233), &[21, 22, 23, 24]),
    ])]);
    assert_eq!(ns_of(&out[0].events[2]), (Some("L"), Some("S")));
    assert_eq!(ns_of(&out[0].events[3]), (Some("L"), Some("S")));
    assert_eq!(ns_of(&out[0].events[6]), (Some("L"), None));
    assert_eq!(ns_of(&out[0].events[7]), (Some("L"), Some("S1")));
    assert_eq!(ns_of(&out[0].events[8]), (Some("L"), Some("S2")));
    assert_eq!(ns_of(&out[0].events[9]), (None, None));
}

#[test]
fn nameless_unresolved_replay_preserves_reconstructed_explicit_namespace() {
    let nameless_ab = with(
        with(
            with(
                store_on("GPU", &[1240, 1241], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        ),
        "extra_keys",
        json!([["L", "S"], ["L"]]),
    );
    let nameless_b_replay = with(
        with(
            with(
                store_on("GPU", &[1241], Some(1240), &[5, 6, 7, 8]),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        ),
        "cache_salt",
        json!("S"),
    );
    let (out, _) = normalize_all(vec![one(vec![
        nameless_ab,
        remove_on("GPU", &[1240]),
        nameless_b_replay,
        store_on("GPU", &[1242], Some(1241), &[9, 10, 11, 12]),
    ])]);
    assert_eq!(ns_of(&out[0].events[3]), (Some("L"), Some("S")));
}
