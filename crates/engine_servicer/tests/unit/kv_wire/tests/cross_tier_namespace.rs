use super::*;

fn store_on(medium: &str, hashes: &[i64], parent: Option<i64>, tokens: &[u32]) -> Value {
    with(store(hashes, parent, tokens), "medium", json!(medium))
}

fn remove_on(medium: &str, hashes: &[i64]) -> Value {
    with(remove(hashes), "medium", json!(medium))
}

fn nameless_on(medium: &str, hashes: &[i64], parent: Option<i64>, tokens: &[u32]) -> Value {
    with(
        with(
            store_on(medium, hashes, parent, tokens),
            "group_idx",
            Value::Null,
        ),
        "kv_cache_spec_kind",
        json!("sliding_window"),
    )
}

#[test]
fn vllm_root_salt_on_device_propagates_to_spilled_host_child_and_survives_device_eviction() {
    let (batches, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[10], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["salt-a"]]),
        ),
        store_on("CPU", &[11], Some(10), &[5, 6, 7, 8]),
        remove_on("GPU", &[10]),
        store_on("CPU", &[12], Some(11), &[9, 10, 11, 12]),
        store_on(
            "DISK",
            &[13, 14],
            Some(12),
            &[13, 14, 15, 16, 17, 18, 19, 20],
        ),
    ])]);
    let events = &batches[0].events;
    assert_eq!(stored(&events[0]).cache_salt.as_deref(), Some("salt-a"));
    assert_eq!(
        stored(&events[1]).cache_salt.as_deref(),
        Some("salt-a"),
        "spilled Host child must inherit Device root cache_salt"
    );
    assert_eq!(
        stored(&events[3]).cache_salt.as_deref(),
        Some("salt-a"),
        "Host grandchild must inherit after Device root eviction"
    );
    assert_eq!(
        stored(&events[4]).cache_salt.as_deref(),
        Some("salt-a"),
        "Disk multi-block spill must inherit across Device -> Host -> Disk"
    );
}

#[test]
fn lora_name_and_inferred_salt_inherit_and_disambiguate_across_tiers() {
    let (batches, _) = normalize_all(vec![one(vec![
        // Explicit lora_name + extra_keys salt on Device -> child on Host omitting both.
        with(
            with(
                store_on("GPU", &[20], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-x"),
            ),
            "extra_keys",
            json!([["adapter-x", "salt-x"]]),
        ),
        store_on("CPU", &[21], Some(20), &[5, 6, 7, 8]),
        // Inferred salt + alt_salt on Device (lora_name omitted) -> disambiguated on Host and Disk.
        with(
            store_on("GPU", &[30], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter-y", "salt-y"]]),
        ),
        with(
            store_on("CPU", &[31], Some(30), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter-y"),
        ),
        store_on("CPU", &[32], Some(30), &[9, 10, 11, 12]),
        with(
            store_on("DISK", &[33], Some(32), &[13, 14, 15, 16]),
            "lora_name",
            json!("adapter-y"),
        ),
    ])]);
    let events = &batches[0].events;
    let host_child = stored(&events[1]);
    assert_eq!(host_child.lora_name.as_deref(), Some("adapter-x"));
    assert_eq!(host_child.cache_salt.as_deref(), Some("salt-x"));

    let host_disambiguated = stored(&events[3]);
    assert_eq!(host_disambiguated.lora_name.as_deref(), Some("adapter-y"));
    assert_eq!(host_disambiguated.cache_salt.as_deref(), Some("salt-y"));

    let host_inferred = stored(&events[4]);
    assert_eq!(host_inferred.lora_name, None);
    assert_eq!(host_inferred.cache_salt.as_deref(), Some("adapter-y"));

    let disk_disambiguated = stored(&events[5]);
    assert_eq!(disk_disambiguated.lora_name.as_deref(), Some("adapter-y"));
    assert_eq!(disk_disambiguated.cache_salt.as_deref(), Some("salt-y"));
}

#[test]
fn reverse_cross_tier_host_parent_to_device_child_and_three_tier_chain() {
    let (batches, _) = normalize_all(vec![one(vec![
        with(
            store_on("CPU", &[40], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("host-salt"),
        ),
        store_on("GPU", &[41], Some(40), &[5, 6, 7, 8]),
        store_on("DISK", &[42], Some(41), &[9, 10, 11, 12]),
    ])]);
    let events = &batches[0].events;
    assert_eq!(stored(&events[1]).cache_salt.as_deref(), Some("host-salt"));
    assert_eq!(stored(&events[2]).cache_salt.as_deref(), Some("host-salt"));
}

#[test]
fn same_tier_parent_wins_and_cross_tier_fallback_prefers_explicit_then_lowest_tier() {
    let (batches, _) = normalize_all(vec![one(vec![
        // Same-tier preference + ascending tier order (Device=1 < Host=2) for Disk child.
        with(
            store_on("GPU", &[50], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("dev-salt"),
        ),
        with(
            store_on("CPU", &[50], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("host-salt"),
        ),
        store_on("CPU", &[51], Some(50), &[5, 6, 7, 8]),
        store_on("GPU", &[52], Some(50), &[9, 10, 11, 12]),
        store_on("DISK", &[53], Some(50), &[13, 14, 15, 16]),
        // Explicit salt on Host beats inferred extra_keys salt on Device for Disk child.
        with(
            store_on("GPU", &[60], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["inferred-salt"]]),
        ),
        with(
            store_on("CPU", &[60], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("explicit-salt"),
        ),
        store_on("DISK", &[61], Some(60), &[5, 6, 7, 8]),
    ])]);
    let events = &batches[0].events;
    assert_eq!(stored(&events[2]).cache_salt.as_deref(), Some("host-salt"));
    assert_eq!(stored(&events[3]).cache_salt.as_deref(), Some("dev-salt"));
    assert_eq!(stored(&events[4]).cache_salt.as_deref(), Some("dev-salt"));
    assert_eq!(
        stored(&events[7]).cache_salt.as_deref(),
        Some("explicit-salt")
    );
}

#[test]
fn cross_tier_parent_never_leaks_across_ranks() {
    let (batches, _) = normalize_all(vec![
        json!([
            1700000000.5,
            [with(
                with(
                    store_on("GPU", &[70], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("rank0-lora"),
                ),
                "cache_salt",
                json!("rank0-salt"),
            )],
            0
        ]),
        json!([
            1700000001.0,
            [
                store_on("CPU", &[71], Some(70), &[5, 6, 7, 8]),
                store_on("GPU", &[72], Some(70), &[9, 10, 11, 12]),
            ],
            1
        ]),
    ]);
    for event in &batches[1].events {
        let s = stored(event);
        assert_eq!(s.lora_name, None, "must not leak lora_name across ranks");
        assert_eq!(s.cache_salt, None, "must not leak cache_salt across ranks");
    }
}

#[test]
fn nameless_non_main_child_on_host_resolves_parent_across_tiers() {
    let (batches, _) = normalize_all(vec![one(vec![
        store_on("GPU", &[80], None, &[1, 2, 3, 4]),
        with(
            nameless_on("CPU", &[81], None, &[5, 6, 7, 8]),
            "cache_salt",
            json!("stale-salt"),
        ),
        nameless_on("CPU", &[81], Some(80), &[5, 6, 7, 8]),
        nameless_on("CPU", &[82], Some(81), &[9, 10, 11, 12]),
        with(
            nameless_on("GPU", &[90], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("nameless-dev"),
        ),
        with(
            nameless_on("CPU", &[91], None, &[5, 6, 7, 8]),
            "lora_name",
            json!("stale-on-91"),
        ),
        nameless_on("CPU", &[91], Some(90), &[5, 6, 7, 8]),
        nameless_on("CPU", &[92], Some(91), &[9, 10, 11, 12]),
        with(
            nameless_on("CPU", &[83], None, &[5, 6, 7, 8]),
            "cache_salt",
            json!("keep-when-evicted"),
        ),
        remove_on("GPU", &[80]),
        nameless_on("CPU", &[83], Some(80), &[5, 6, 7, 8]),
        nameless_on("CPU", &[84], Some(83), &[9, 10, 11, 12]),
    ])]);
    let events = &batches[0].events;
    assert_eq!(
        stored(&events[3]).cache_salt,
        None,
        "resolved unsalted Device parent must clear stale Host nameless namespace"
    );
    let grandchild_92 = stored(&events[7]);
    assert_eq!(
        grandchild_92.cache_salt.as_deref(),
        Some("nameless-dev"),
        "nameless Device parent namespace must propagate to Host nameless child"
    );
    assert_eq!(
        grandchild_92.lora_name, None,
        "resolved Device nameless parent must replace stale Host nameless lora_name"
    );
    assert_eq!(
        stored(&events[11]).cache_salt.as_deref(),
        Some("keep-when-evicted"),
        "evicted Device parent leaves parent_unresolved=true and preserves Host nameless entry"
    );
}

#[test]
fn same_tier_live_unsalted_parent_is_authoritative_and_live_copies_beat_gap_namespaces() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;

    // 1) Same-tier live unsalted copy on Host must NOT inherit Device's salted copy.
    let b0 = normalize(
        &mut normalizer,
        one(vec![
            with(
                store_on("GPU", &[110], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("dev-only-salt"),
            ),
            store_on("CPU", &[110], None, &[1, 2, 3, 4]),
            store_on("CPU", &[111], Some(110), &[5, 6, 7, 8]),
        ]),
        0,
        &mut event_id,
    );
    assert_eq!(
        stored(&b0.events[2]).cache_salt,
        None,
        "live unsalted same-tier Host parent must not fall back to Device salt"
    );

    // 2) Pre-gap Device salt moves to Device.gap_namespaces; post-gap live Host copies (both
    // salted and unsalted) must beat stale Device.gap_namespaces for Device and Disk children.
    let _ = normalize(
        &mut normalizer,
        one(vec![
            with(
                store_on("GPU", &[120], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("stale-pre-gap"),
            ),
            with(
                store_on("GPU", &[125], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("stale-pre-gap-2"),
            ),
        ]),
        1,
        &mut event_id,
    );
    normalizer.clear_gap_blocks(Some(0));
    let b2 = normalize(
        &mut normalizer,
        one(vec![
            with(
                store_on("CPU", &[120], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("live-post-gap"),
            ),
            store_on("GPU", &[121], Some(120), &[5, 6, 7, 8]),
            store_on("DISK", &[122], Some(120), &[9, 10, 11, 12]),
            store_on("CPU", &[125], None, &[1, 2, 3, 4]),
            store_on("GPU", &[126], Some(125), &[5, 6, 7, 8]),
            store_on("DISK", &[127], Some(125), &[9, 10, 11, 12]),
        ]),
        5,
        &mut event_id,
    );
    assert_eq!(
        stored(&b2.events[1]).cache_salt.as_deref(),
        Some("live-post-gap"),
        "live Host copy must beat stale same-tier Device gap_namespaces"
    );
    assert_eq!(
        stored(&b2.events[2]).cache_salt.as_deref(),
        Some("live-post-gap"),
        "live Host copy must beat stale lower-tier Device gap_namespaces for Disk child"
    );
    assert_eq!(
        stored(&b2.events[4]).cache_salt,
        None,
        "live unsalted Host copy must beat stale Device gap_namespaces"
    );
    assert_eq!(
        stored(&b2.events[5]).cache_salt,
        None,
        "live unsalted Host copy must block Disk fallback to stale Device gap_namespaces"
    );
}

#[test]
fn fallback_tie_breaks_explicit_salt_over_lora_only_and_is_tier_insertion_order_independent() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;

    // Reverse insertion order: Host before Device -> Disk still picks Device (1 < 2);
    // Disk before Host -> External still picks Host (2 < 3).
    let b0 = normalize(
        &mut normalizer,
        one(vec![
            with(
                store_on("CPU", &[140], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("host-140"),
            ),
            with(
                store_on("GPU", &[140], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("dev-140"),
            ),
            store_on("DISK", &[141], Some(140), &[5, 6, 7, 8]),
            with(
                store_on("DISK", &[145], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("disk-145"),
            ),
            with(
                store_on("CPU", &[145], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("host-145"),
            ),
            store_on("REMOTE", &[146], Some(145), &[5, 6, 7, 8]),
            // Device has lora_name-only (cache_salt: None), Host has explicit cache_salt:
            // explicit salt on Host must beat lora_name-only on Device for Disk child.
            with(
                store_on("GPU", &[150], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("lora-only"),
            ),
            with(
                store_on("CPU", &[150], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("explicit-150"),
            ),
            store_on("DISK", &[151], Some(150), &[5, 6, 7, 8]),
            // Device has inferred extra_keys with alt_salt, Host has lora_name-only:
            // neither has an explicit salt, so Device (1 < 2) wins and preserves alt_salt.
            with(
                store_on("GPU", &[155], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter-z", "salt-z"]]),
            ),
            with(
                store_on("CPU", &[155], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-z"),
            ),
            with(
                store_on("DISK", &[156], Some(155), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter-z"),
            ),
            // Evicting Device parent before Host child arrives yields None.
            with(
                store_on("GPU", &[160], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("evicted-before-child"),
            ),
            remove_on("GPU", &[160]),
            store_on("CPU", &[161], Some(160), &[5, 6, 7, 8]),
        ]),
        0,
        &mut event_id,
    );
    assert_eq!(stored(&b0.events[2]).cache_salt.as_deref(), Some("dev-140"));
    assert_eq!(
        stored(&b0.events[5]).cache_salt.as_deref(),
        Some("host-145")
    );
    assert_eq!(
        stored(&b0.events[8]).cache_salt.as_deref(),
        Some("explicit-150")
    );
    assert_eq!(stored(&b0.events[11]).cache_salt.as_deref(), Some("salt-z"));
    assert_eq!(stored(&b0.events[14]).cache_salt, None);

    // Same explicit-salt-over-lora-only precedence inside gap_namespaces fallback.
    normalizer.clear_gap_blocks(Some(0));
    let b1 = normalize(
        &mut normalizer,
        one(vec![store_on("DISK", &[152], Some(150), &[9, 10, 11, 12])]),
        5,
        &mut event_id,
    );
    assert_eq!(
        stored(&b1.events[0]).cache_salt.as_deref(),
        Some("explicit-150")
    );
}

#[test]
fn verify_hashes_resolves_parent_digest_across_tiers_on_live_gap_and_nameless_parents() {
    use crate::engine_hash::{sglang_chain, sglang_salt_seed, vllm_block, vllm_event_int};

    // 1) SGLang salted chain across Device -> Host -> Disk and reverse Host -> Device.
    let seed = sglang_salt_seed("tenant-h");
    let chain = sglang_chain(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4, Some(&seed));
    let (h0, h1, h2) = (chain[0].1, chain[1].1, chain[2].1);
    let mut sgl = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    let _ = normalize(
        &mut sgl,
        one(vec![
            with(
                store_on("GPU", &[h0], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("tenant-h"),
            ),
            store_on("CPU", &[h1], Some(h0), &[5, 6, 7, 8]),
            store_on("DISK", &[h2], Some(h1), &[9, 10, 11, 12]),
        ]),
        0,
        &mut event_id,
    );
    let rev = sglang_chain(&[21, 22, 23, 24, 25, 26, 27, 28], 4, None);
    let _ = normalize(
        &mut sgl,
        one(vec![
            store_on("CPU", &[rev[0].1], None, &[21, 22, 23, 24]),
            store_on("GPU", &[rev[1].1], Some(rev[0].1), &[25, 26, 27, 28]),
        ]),
        1,
        &mut event_id,
    );
    assert_eq!(
        (
            sgl.counts().hash_checked,
            sgl.counts().hash_mismatch,
            sgl.counts().hash_unverifiable
        ),
        (5, 0, 0)
    );

    // 2) Gap digest cross-tier: clear_gap_blocks moves h0 to Device.gap_digests; Host child verifies.
    sgl.clear_gap_blocks(Some(0));
    let _ = normalize(
        &mut sgl,
        one(vec![store_on("CPU", &[h1], Some(h0), &[5, 6, 7, 8])]),
        5,
        &mut event_id,
    );
    assert_eq!(
        (
            sgl.counts().hash_checked,
            sgl.counts().hash_mismatch,
            sgl.counts().hash_unverifiable
        ),
        (6, 0, 0)
    );

    // 3) Nameless digest cross-tier: Device nameless parent -> Host nameless child verifies.
    let nl = sglang_chain(&[31, 32, 33, 34, 35, 36, 37, 38], 4, None);
    let _ = normalize(
        &mut sgl,
        one(vec![
            nameless_on("GPU", &[nl[0].1], None, &[31, 32, 33, 34]),
            nameless_on("CPU", &[nl[1].1], Some(nl[0].1), &[35, 36, 37, 38]),
        ]),
        6,
        &mut event_id,
    );
    assert_eq!(
        (
            sgl.counts().hash_checked,
            sgl.counts().hash_mismatch,
            sgl.counts().hash_unverifiable
        ),
        (8, 0, 0)
    );

    // 4) vLLM SHA256-CBOR chain across Device -> Host verifies without hash_unverifiable.
    let d0 = vllm_block(None, &[1, 2, 3, 4], None);
    let d1 = vllm_block(Some(&d0), &[5, 6, 7, 8], None);
    let (v0, v1) = (vllm_event_int(&d0), vllm_event_int(&d1));
    let mut vllm = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let _ = normalize(
        &mut vllm,
        one(vec![
            store_on("GPU", &[v0], None, &[1, 2, 3, 4]),
            store_on("CPU", &[v1], Some(v0), &[5, 6, 7, 8]),
        ]),
        0,
        &mut 0,
    );
    assert_eq!(
        (
            vllm.counts().hash_checked,
            vllm.counts().hash_mismatch,
            vllm.counts().hash_unverifiable
        ),
        (2, 0, 0)
    );
}

#[test]
fn gap_parent_on_device_resolves_nameless_child_on_host_without_merging_stale_lora() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;
    let _ = normalize(
        &mut normalizer,
        one(vec![with(
            store_on("GPU", &[100], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("gap-salt"),
        )]),
        0,
        &mut event_id,
    );
    normalizer.clear_gap_blocks(Some(0));
    let after_gap = normalize(
        &mut normalizer,
        one(vec![
            store_on("GPU", &[200], None, &[1, 2, 3, 4]),
            with(
                nameless_on("CPU", &[101], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("stale-lora"),
            ),
            nameless_on("CPU", &[101], Some(100), &[5, 6, 7, 8]),
            nameless_on("CPU", &[102], Some(101), &[9, 10, 11, 12]),
        ]),
        5,
        &mut event_id,
    );
    let grandchild = stored(&after_gap.events[3]);
    assert_eq!(grandchild.cache_salt.as_deref(), Some("gap-salt"));
    assert_eq!(
        grandchild.lora_name, None,
        "resolved Device gap_namespaces parent must replace stale Host nameless lora_name"
    );
}

#[test]
fn unresolved_live_copy_falls_through_to_gap_metadata_until_resolved_or_evicted() {
    use crate::engine_hash::{vllm_block, vllm_event_int, VllmExtraKey};

    let d_a = vllm_block(
        None,
        &[1, 2, 3, 4],
        Some(&[VllmExtraKey::CacheSalt("salt-a".to_string())]),
    );
    let d_b = vllm_block(Some(&d_a), &[5, 6, 7, 8], None);
    let d_c = vllm_block(Some(&d_b), &[9, 10, 11, 12], None);
    let d_d = vllm_block(Some(&d_b), &[13, 14, 15, 16], None);
    let (a, b, c, d) = (
        vllm_event_int(&d_a),
        vllm_event_int(&d_b),
        vllm_event_int(&d_c),
        vllm_event_int(&d_d),
    );

    let mut normalizer = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let mut event_id = 0;
    let _ = normalize(
        &mut normalizer,
        one(vec![
            with(
                store_on("GPU", &[a], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["salt-a"]]),
            ),
            store_on("GPU", &[b], Some(a), &[5, 6, 7, 8]),
            remove_on("GPU", &[a]),
        ]),
        0,
        &mut event_id,
    );
    normalizer.clear_gap_blocks(Some(0));

    let post_gap = normalize(
        &mut normalizer,
        one(vec![
            store_on("CPU", &[b], Some(a), &[5, 6, 7, 8]),
            store_on("GPU", &[c], Some(b), &[9, 10, 11, 12]),
            store_on("CPU", &[d], Some(b), &[13, 14, 15, 16]),
        ]),
        5,
        &mut event_id,
    );
    assert_eq!(stored(&post_gap.events[0]).cache_salt, None);
    assert_eq!(
        stored(&post_gap.events[1]).cache_salt.as_deref(),
        Some("salt-a"),
        "unresolved CPU replay of B must not mask GPU.gap_namespaces[B] for GPU child C"
    );
    assert_eq!(
        stored(&post_gap.events[2]).cache_salt.as_deref(),
        Some("salt-a"),
        "unresolved CPU copy of B must also fall through to GPU.gap_namespaces[B] for CPU child D"
    );
    assert_eq!(
        (
            normalizer.counts().hash_checked,
            normalizer.counts().hash_mismatch,
            normalizer.counts().hash_unverifiable
        ),
        (4, 0, 1)
    );

    // Re-storing B on CPU as a known-unsalted root clears unresolved_copies[B], making CPU
    // authoritative unsalted for subsequent CPU children.
    let resolved = normalize(
        &mut normalizer,
        one(vec![
            store_on("CPU", &[b], None, &[5, 6, 7, 8]),
            store_on("CPU", &[9001], Some(b), &[17, 18, 19, 20]),
        ]),
        6,
        &mut event_id,
    );
    assert_eq!(stored(&resolved.events[1]).cache_salt, None);

    // Evicting an unresolved copy must clear unresolved_copies so a later known-unsalted store
    // starts resolved; also verify an unresolved copy alone does not mark a child resolved.
    let mut n2 = Normalizer::new();
    let mut eid = 0;
    let _ = normalize(
        &mut n2,
        one(vec![
            with(
                store_on("GPU", &[500], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("gap-500"),
            ),
            with(
                store_on("GPU", &[511], None, &[5, 6, 7, 8]),
                "cache_salt",
                json!("gap-511"),
            ),
        ]),
        0,
        &mut eid,
    );
    n2.clear_gap_blocks(Some(0));
    let b_evict = normalize(
        &mut n2,
        one(vec![
            store_on("CPU", &[500], Some(999_999), &[1, 2, 3, 4]),
            remove_on("CPU", &[500]),
            store_on("CPU", &[500], None, &[1, 2, 3, 4]),
            store_on("CPU", &[501], Some(500), &[5, 6, 7, 8]),
            store_on("CPU", &[510], Some(999_999), &[1, 2, 3, 4]),
            store_on("CPU", &[511], Some(510), &[5, 6, 7, 8]),
            store_on("GPU", &[512], Some(511), &[9, 10, 11, 12]),
        ]),
        5,
        &mut eid,
    );
    assert_eq!(stored(&b_evict.events[3]).cache_salt, None);
    assert_eq!(
        stored(&b_evict.events[6]).cache_salt.as_deref(),
        Some("gap-511"),
        "child of an unresolved copy stays unresolved and falls through to GPU.gap_namespaces"
    );
}

#[test]
fn unresolved_partial_lora_copy_falls_through_to_gap_and_preserves_partial_without_gap() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;

    let _ = normalize(
        &mut normalizer,
        one(vec![
            with(
                with(
                    store_on("GPU", &[600], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "extra_keys",
                json!([["adapter", "salt-1"]]),
            ),
            with(
                with(
                    store_on("GPU", &[601], Some(600), &[5, 6, 7, 8]),
                    "lora_name",
                    json!("adapter"),
                ),
                "extra_keys",
                json!([["adapter"]]),
            ),
            remove_on("GPU", &[600]),
            with(
                with(
                    store_on("GPU", &[610], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("salt-1"),
            ),
        ]),
        0,
        &mut event_id,
    );
    normalizer.clear_gap_blocks(Some(0));

    let post_gap = normalize(
        &mut normalizer,
        one(vec![
            with(
                with(
                    store_on("CPU", &[601], Some(600), &[5, 6, 7, 8]),
                    "lora_name",
                    json!("adapter"),
                ),
                "extra_keys",
                json!([["adapter"]]),
            ),
            store_on("GPU", &[602], Some(601), &[9, 10, 11, 12]),
            with(
                store_on("CPU", &[610], Some(999_999), &[1, 2, 3, 4]),
                "cache_salt",
                json!("salt-1"),
            ),
            store_on("GPU", &[611], Some(610), &[5, 6, 7, 8]),
            with(
                store_on("CPU", &[620], Some(999_999), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-only"),
            ),
            store_on("GPU", &[621], Some(620), &[5, 6, 7, 8]),
            // Complete explicit (lora, salt) re-store resolves CPU copy and beats gap_namespaces.
            with(
                with(
                    store_on("CPU", &[601], Some(600), &[5, 6, 7, 8]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("salt-2"),
            ),
            store_on("GPU", &[603], Some(601), &[13, 14, 15, 16]),
            // Unresolved partial replay onto an existing live CPU copy preserves its known salt.
            with(
                store_on("CPU", &[601], Some(600), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            store_on("CPU", &[604], Some(601), &[17, 18, 19, 20]),
        ]),
        5,
        &mut event_id,
    );
    let gpu_c = stored(&post_gap.events[1]);
    assert_eq!(gpu_c.lora_name.as_deref(), Some("adapter"));
    assert_eq!(gpu_c.cache_salt.as_deref(), Some("salt-1"));

    let salt_only_child = stored(&post_gap.events[3]);
    assert_eq!(salt_only_child.lora_name.as_deref(), Some("adapter"));
    assert_eq!(salt_only_child.cache_salt.as_deref(), Some("salt-1"));

    let no_gap_child = stored(&post_gap.events[5]);
    assert_eq!(no_gap_child.lora_name.as_deref(), Some("adapter-only"));
    assert_eq!(no_gap_child.cache_salt, None);

    let resolved_child = stored(&post_gap.events[7]);
    assert_eq!(resolved_child.lora_name.as_deref(), Some("adapter"));
    assert_eq!(resolved_child.cache_salt.as_deref(), Some("salt-2"));

    let merged_live_child = stored(&post_gap.events[9]);
    assert_eq!(merged_live_child.lora_name.as_deref(), Some("adapter"));
    assert_eq!(merged_live_child.cache_salt.as_deref(), Some("salt-2"));
}

#[test]
fn inferred_replay_preserves_disambiguated_lora_and_salt_but_replaces_mismatched_stale_entries() {
    let (batches, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[300], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        with(
            with(
                nameless_on("CPU", &[301], Some(300), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        nameless_on("CPU", &[301], Some(300), &[5, 6, 7, 8]),
        nameless_on("CPU", &[302], Some(301), &[9, 10, 11, 12]),
        // Negative cases: wrong cache_salt or wrong lora_name must NOT be preserved.
        with(
            with(
                nameless_on("CPU", &[311], Some(300), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("wrong-tenant"),
        ),
        nameless_on("CPU", &[311], Some(300), &[5, 6, 7, 8]),
        nameless_on("CPU", &[312], Some(311), &[9, 10, 11, 12]),
        with(
            with(
                nameless_on("CPU", &[321], Some(300), &[5, 6, 7, 8]),
                "lora_name",
                json!("other-adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        nameless_on("CPU", &[321], Some(300), &[5, 6, 7, 8]),
        nameless_on("CPU", &[322], Some(321), &[9, 10, 11, 12]),
        // Live track_copies replay also preserves confirmed (lora_name, cache_salt).
        with(
            with(
                store_on("CPU", &[331], Some(300), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        store_on("CPU", &[331], Some(300), &[5, 6, 7, 8]),
        store_on("CPU", &[332], Some(331), &[9, 10, 11, 12]),
    ])]);
    let events = &batches[0].events;
    let preserved = stored(&events[3]);
    assert_eq!(preserved.lora_name.as_deref(), Some("adapter"));
    assert_eq!(preserved.cache_salt.as_deref(), Some("tenant"));

    let wrong_salt = stored(&events[6]);
    assert_eq!(wrong_salt.lora_name, None);
    assert_eq!(wrong_salt.cache_salt.as_deref(), Some("adapter"));

    let wrong_lora = stored(&events[9]);
    assert_eq!(wrong_lora.lora_name, None);
    assert_eq!(wrong_lora.cache_salt.as_deref(), Some("adapter"));

    let live_preserved = stored(&events[12]);
    assert_eq!(live_preserved.lora_name.as_deref(), Some("adapter"));
    assert_eq!(live_preserved.cache_salt.as_deref(), Some("tenant"));
}

#[test]
fn parent_digest_skips_same_tier_missing_digest_and_prefers_matching_then_same_tier_digest() {
    use crate::engine_hash::{sglang_chain, sglang_event_int, sglang_page, sglang_salt_seed};

    // 1) Same-tier live copy without digest falls back to another tier's valid digest.
    let chain = sglang_chain(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 4, None);
    let (r, p, c) = (chain[0].1, chain[1].1, chain[2].1);
    let mut sgl = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut event_id = 0;
    let _ = normalize(
        &mut sgl,
        one(vec![
            store_on("GPU", &[r], None, &[1, 2, 3, 4]),
            remove_on("GPU", &[r]),
            store_on("CPU", &[p], Some(r), &[5, 6, 7, 8]),
            store_on("GPU", &[r], None, &[1, 2, 3, 4]),
            store_on("GPU", &[p], Some(r), &[5, 6, 7, 8]),
            store_on("CPU", &[c], Some(p), &[9, 10, 11, 12]),
        ]),
        0,
        &mut event_id,
    );
    assert_eq!(
        (
            sgl.counts().hash_checked,
            sgl.counts().hash_mismatch,
            sgl.counts().hash_unverifiable
        ),
        (4, 0, 1)
    );

    // 2) Cross-tier tie-break prefers hash-matching digest (CPU) over mismatched lower tier (GPU).
    let seed = sglang_salt_seed("tenant-m");
    let salted = sglang_chain(&[41, 42, 43, 44, 45, 46, 47, 48], 4, Some(&seed));
    let (h0, h1) = (salted[0].1, salted[1].1);
    let mut tie = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut tid = 0;
    let _ = normalize(
        &mut tie,
        one(vec![
            with(
                store_on("CPU", &[h0], None, &[41, 42, 43, 44]),
                "cache_salt",
                json!("tenant-m"),
            ),
            store_on("GPU", &[h0], None, &[99, 99, 99, 99]),
            store_on("DISK", &[h1], Some(h0), &[45, 46, 47, 48]),
        ]),
        0,
        &mut tid,
    );
    assert_eq!(
        (
            tie.counts().hash_checked,
            tie.counts().hash_mismatch,
            tie.counts().hash_unverifiable
        ),
        (3, 1, 0)
    );

    // 3) Same-tier digest preference breaks ties when both tiers hold mismatched digests.
    let d_cpu = sglang_page(None, &[5, 6, 7, 8]);
    let child_from_cpu = sglang_event_int(&sglang_page(Some(&d_cpu), &[9, 10, 11, 12]));
    let _ = normalize(
        &mut tie,
        one(vec![
            store_on("GPU", &[777], None, &[1, 2, 3, 4]),
            store_on("CPU", &[777], None, &[5, 6, 7, 8]),
            store_on("CPU", &[child_from_cpu], Some(777), &[9, 10, 11, 12]),
        ]),
        1,
        &mut tid,
    );
    assert_eq!(
        (
            tie.counts().hash_checked,
            tie.counts().hash_mismatch,
            tie.counts().hash_unverifiable
        ),
        (6, 3, 0)
    );

    // 4) Verified gap digest beats a mismatched live digest across provenance levels.
    let gap_seed = sglang_salt_seed("tenant-g");
    let gap_chain = sglang_chain(&[51, 52, 53, 54, 55, 56, 57, 58], 4, Some(&gap_seed));
    let (g0, g1) = (gap_chain[0].1, gap_chain[1].1);
    let mut g_norm = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut gid = 0;
    let _ = normalize(
        &mut g_norm,
        one(vec![with(
            store_on("CPU", &[g0], None, &[51, 52, 53, 54]),
            "cache_salt",
            json!("tenant-g"),
        )]),
        0,
        &mut gid,
    );
    g_norm.clear_gap_blocks(Some(0));
    let _ = normalize(
        &mut g_norm,
        one(vec![
            store_on("GPU", &[g0], None, &[51, 52, 53, 54]),
            store_on("CPU", &[g1], Some(g0), &[55, 56, 57, 58]),
        ]),
        5,
        &mut gid,
    );
    assert_eq!(
        (
            g_norm.counts().hash_checked,
            g_norm.counts().hash_mismatch,
            g_norm.counts().hash_unverifiable
        ),
        (3, 1, 0)
    );
}

#[test]
fn gap_recovery_preserves_unresolved_status_without_promoting_partial_parent() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;
    let _ = normalize(
        &mut normalizer,
        one(vec![
            with(
                store_on("CPU", &[700], Some(999_700), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-p"),
            ),
            with(
                with(
                    store_on("GPU", &[701], Some(700), &[5, 6, 7, 8]),
                    "lora_name",
                    json!("adapter-p"),
                ),
                "cache_salt",
                json!("salt-p"),
            ),
        ]),
        0,
        &mut event_id,
    );
    normalizer.clear_gap_blocks(Some(0));
    let post_gap = normalize(
        &mut normalizer,
        one(vec![
            store_on("CPU", &[701], Some(700), &[5, 6, 7, 8]),
            store_on("GPU", &[702], Some(701), &[9, 10, 11, 12]),
            // Child of unresolved gap parent 700 still recovers its partial LoRA when no resolved record exists.
            store_on("CPU", &[703], Some(700), &[13, 14, 15, 16]),
        ]),
        5,
        &mut event_id,
    );
    let gpu_c = stored(&post_gap.events[1]);
    assert_eq!(gpu_c.lora_name.as_deref(), Some("adapter-p"));
    assert_eq!(gpu_c.cache_salt.as_deref(), Some("salt-p"));
    let child_703 = stored(&post_gap.events[2]);
    assert_eq!(child_703.lora_name.as_deref(), Some("adapter-p"));
    assert_eq!(child_703.cache_salt, None);
}

#[test]
fn local_explicit_lora_disambiguates_inferred_salt_inherited_from_other_tier() {
    let (batches, _) = normalize_all(vec![one(vec![
        // Single-key extra_keys -> ("adapter", None).
        with(
            store_on("GPU", &[710], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter"]]),
        ),
        store_on("GPU", &[711], Some(710), &[5, 6, 7, 8]),
        remove_on("GPU", &[710]),
        with(
            store_on("CPU", &[711], Some(710), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter"),
        ),
        store_on("CPU", &[712], Some(711), &[9, 10, 11, 12]),
        // Two-key extra_keys -> ("adapter2", Some("tenant2")).
        with(
            store_on("GPU", &[720], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter2", "tenant2"]]),
        ),
        store_on("GPU", &[721], Some(720), &[5, 6, 7, 8]),
        remove_on("GPU", &[720]),
        with(
            store_on("CPU", &[721], Some(720), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter2"),
        ),
        store_on("CPU", &[722], Some(721), &[9, 10, 11, 12]),
        // Negative: non-matching local LoRA must NOT disambiguate or replace GPU's inferred salt.
        with(
            store_on("GPU", &[730], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["real-salt"]]),
        ),
        store_on("GPU", &[731], Some(730), &[5, 6, 7, 8]),
        remove_on("GPU", &[730]),
        with(
            store_on("CPU", &[731], Some(730), &[5, 6, 7, 8]),
            "lora_name",
            json!("other-lora"),
        ),
        store_on("CPU", &[732], Some(731), &[9, 10, 11, 12]),
    ])]);
    let events = &batches[0].events;
    let c1 = stored(&events[4]);
    assert_eq!(c1.lora_name.as_deref(), Some("adapter"));
    assert_eq!(c1.cache_salt, None);

    let c2 = stored(&events[9]);
    assert_eq!(c2.lora_name.as_deref(), Some("adapter2"));
    assert_eq!(c2.cache_salt.as_deref(), Some("tenant2"));

    let c3 = stored(&events[14]);
    assert_eq!(c3.lora_name, None);
    assert_eq!(c3.cache_salt.as_deref(), Some("real-salt"));
}

#[test]
fn inferred_duplicate_resolution_upgrades_entire_multi_block_chain_and_forwarded_event() {
    let (batches, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[740], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        with(
            with(
                store_on("CPU", &[741], Some(740), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        store_on("CPU", &[741, 742], Some(740), &[5, 6, 7, 8, 9, 10, 11, 12]),
        store_on("CPU", &[743], Some(742), &[13, 14, 15, 16]),
        // Same chain-wide upgrade on nameless stores.
        with(
            with(
                nameless_on("CPU", &[751], Some(740), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        nameless_on("CPU", &[751, 752], Some(740), &[5, 6, 7, 8, 9, 10, 11, 12]),
        nameless_on("CPU", &[753], Some(752), &[13, 14, 15, 16]),
        // Explicit (non-inferred) re-store with lora_name + matching cache_salt must keep lora_name.
        with(
            store_on("CPU", &[745], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt-745"),
        ),
        with(
            with(
                store_on("CPU", &[745], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-745"),
            ),
            "cache_salt",
            json!("salt-745"),
        ),
    ])]);
    let events = &batches[0].events;
    for &idx in &[2usize, 3, 5, 6] {
        let ev = stored(&events[idx]);
        assert_eq!(ev.lora_name.as_deref(), Some("adapter"));
        assert_eq!(ev.cache_salt.as_deref(), Some("tenant"));
    }
    let explicit_re_store = stored(&events[8]);
    assert_eq!(explicit_re_store.lora_name.as_deref(), Some("adapter-745"));
    assert_eq!(explicit_re_store.cache_salt.as_deref(), Some("salt-745"));
}

#[test]
fn complementary_partial_replays_promote_unresolved_copy_to_resolved_once_complete() {
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;
    let _ = normalize(
        &mut normalizer,
        one(vec![with(
            with(
                store_on("GPU", &[761], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("salt-1"),
        )]),
        0,
        &mut event_id,
    );
    normalizer.clear_gap_blocks(Some(0));
    let post_gap = normalize(
        &mut normalizer,
        one(vec![
            with(
                store_on("CPU", &[761], Some(999_760), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            // Repeating the same partial lora-only replay keeps 761 unresolved (still falls through to gap salt-1).
            with(
                store_on("CPU", &[761], Some(999_760), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            store_on("GPU", &[762], Some(761), &[9, 10, 11, 12]),
            // Complementary salt-only replay completes ("adapter", "salt-2") and clears unresolved_copies[761].
            with(
                store_on("CPU", &[761], Some(999_760), &[5, 6, 7, 8]),
                "cache_salt",
                json!("salt-2"),
            ),
            store_on("GPU", &[763], Some(761), &[13, 14, 15, 16]),
        ]),
        5,
        &mut event_id,
    );
    let still_gap = stored(&post_gap.events[2]);
    assert_eq!(still_gap.lora_name.as_deref(), Some("adapter"));
    assert_eq!(still_gap.cache_salt.as_deref(), Some("salt-1"));

    let promoted = stored(&post_gap.events[4]);
    assert_eq!(promoted.lora_name.as_deref(), Some("adapter"));
    assert_eq!(promoted.cache_salt.as_deref(), Some("salt-2"));
}

#[test]
fn conflicting_inferred_duplicate_resolutions_and_mismatched_lora_stay_inferred() {
    // 1) M1: conflicting [h1, h2] in BOTH orders must stay salt_inferred (preserve alt_salt),
    // while agreeing [h3, h4] resolves cleanly to ("adapter", "tenant").
    for &(first, second) in &[(801i64, 802i64), (802i64, 801i64)] {
        let (batches, _) = normalize_all(vec![one(vec![
            with(
                store_on("GPU", &[800], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            with(
                store_on("CPU", &[801], None, &[5, 6, 7, 8]),
                "cache_salt",
                json!("adapter"),
            ),
            with(
                with(
                    store_on("CPU", &[802], None, &[9, 10, 11, 12]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("tenant"),
            ),
            store_on(
                "CPU",
                &[first, second],
                Some(800),
                &[5, 6, 7, 8, 9, 10, 11, 12],
            ),
            with(
                store_on("CPU", &[803], Some(second), &[13, 14, 15, 16]),
                "lora_name",
                json!("adapter"),
            ),
        ])]);
        let events = &batches[0].events;
        let replay = stored(&events[3]);
        assert_eq!(replay.lora_name, None);
        assert_eq!(replay.cache_salt.as_deref(), Some("adapter"));
        let child = stored(&events[4]);
        assert_eq!(child.lora_name.as_deref(), Some("adapter"));
        assert_eq!(
            child.cache_salt.as_deref(),
            Some("tenant"),
            "conflict must preserve salt_inferred/alt_salt identically for both hash orders"
        );
    }

    // Agreeing [811, 812] both holding ("adapter", "tenant") resolves chain-wide.
    let (agree, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[810], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        with(
            with(
                store_on("CPU", &[811, 812], Some(810), &[5, 6, 7, 8, 9, 10, 11, 12]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("tenant"),
        ),
        store_on("CPU", &[811, 812], Some(810), &[5, 6, 7, 8, 9, 10, 11, 12]),
    ])]);
    let agreed = stored(&agree[0].events[2]);
    assert_eq!(agreed.lora_name.as_deref(), Some("adapter"));
    assert_eq!(agreed.cache_salt.as_deref(), Some("tenant"));

    // 2) M2: stale ("other-adapter", "adapter") under [["adapter", "tenant"]] must NOT strip
    // salt_inferred/alt_salt via Branch 1.
    let (m2, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[820], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        with(
            with(
                store_on("CPU", &[821], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("other-adapter"),
            ),
            "cache_salt",
            json!("adapter"),
        ),
        store_on("CPU", &[821, 822], Some(820), &[5, 6, 7, 8, 9, 10, 11, 12]),
        with(
            store_on("CPU", &[823], Some(822), &[13, 14, 15, 16]),
            "lora_name",
            json!("adapter"),
        ),
    ])]);
    let m2_child = stored(&m2[0].events[3]);
    assert_eq!(m2_child.lora_name.as_deref(), Some("adapter"));
    assert_eq!(m2_child.cache_salt.as_deref(), Some("tenant"));
}

#[test]
fn local_matching_lora_rejects_contradicting_stale_gap_salt_and_unresolved_nameless_parent_does_not_promote(
) {
    // 1) M3: resolved stale CPU gap ("adapter", "stale-salt") must NOT disambiguate live GPU
    // inferred (None, "adapter", alt=None), while matching resolved gap ("adapter", "tenant")
    // DOES disambiguate live GPU inferred [["adapter", "tenant"]].
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;
    let _ = normalize(
        &mut normalizer,
        one(vec![
            with(
                with(
                    store_on("CPU", &[831], None, &[5, 6, 7, 8]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("stale-salt"),
            ),
            with(
                with(
                    store_on("CPU", &[841], None, &[5, 6, 7, 8]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("tenant"),
            ),
        ]),
        0,
        &mut event_id,
    );
    normalizer.clear_gap_blocks(Some(0));
    let post = normalize(
        &mut normalizer,
        one(vec![
            with(
                store_on("GPU", &[831], None, &[5, 6, 7, 8]),
                "extra_keys",
                json!([["adapter"]]),
            ),
            store_on("CPU", &[832], Some(831), &[9, 10, 11, 12]),
            with(
                store_on("GPU", &[841], None, &[5, 6, 7, 8]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            store_on("CPU", &[842], Some(841), &[9, 10, 11, 12]),
        ]),
        5,
        &mut event_id,
    );
    let stale_child = stored(&post.events[1]);
    assert_eq!(stale_child.lora_name, None);
    assert_eq!(stale_child.cache_salt.as_deref(), Some("adapter"));

    let matched_child = stored(&post.events[3]);
    assert_eq!(matched_child.lora_name.as_deref(), Some("adapter"));
    assert_eq!(matched_child.cache_salt.as_deref(), Some("tenant"));

    // 2) L1: unresolved partial nameless parent on CPU must NOT promote fieldless live CPU child
    // to resolved over GPU.gap_namespaces[851].
    let mut n2 = Normalizer::new();
    let mut eid = 0;
    let _ = normalize(
        &mut n2,
        one(vec![with(
            with(
                store_on("GPU", &[851], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter-n"),
            ),
            "cache_salt",
            json!("salt-n"),
        )]),
        0,
        &mut eid,
    );
    n2.clear_gap_blocks(Some(0));
    let after = normalize(
        &mut n2,
        one(vec![
            with(
                nameless_on("CPU", &[850], Some(999_850), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-n"),
            ),
            store_on("CPU", &[851], Some(850), &[5, 6, 7, 8]),
            store_on("GPU", &[852], Some(851), &[9, 10, 11, 12]),
            // Unresolved nameless parent still supplies partial LoRA when no resolved record exists.
            store_on("CPU", &[853], Some(850), &[13, 14, 15, 16]),
        ]),
        5,
        &mut eid,
    );
    let gpu_852 = stored(&after.events[2]);
    assert_eq!(gpu_852.lora_name.as_deref(), Some("adapter-n"));
    assert_eq!(gpu_852.cache_salt.as_deref(), Some("salt-n"));
    let cpu_853 = stored(&after.events[3]);
    assert_eq!(cpu_853.lora_name.as_deref(), Some("adapter-n"));
    assert_eq!(cpu_853.cache_salt, None);
}
