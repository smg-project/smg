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
    json!({"ts": 1.0, "events": events, "data_parallel_rank": rank})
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
