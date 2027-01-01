use super::*;

fn store_on(medium: &str, hashes: &[i64], parent: Option<i64>, tokens: &[u32]) -> Value {
    with(store(hashes, parent, tokens), "medium", json!(medium))
}

fn remove_on(medium: &str, hashes: &[i64]) -> Value {
    with(remove(hashes), "medium", json!(medium))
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
    let nameless = |medium: &str, hashes: &[i64], parent: Option<i64>, tokens: &[u32]| {
        with(
            with(
                store_on(medium, hashes, parent, tokens),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        )
    };
    let (batches, _) = normalize_all(vec![one(vec![
        // Establish main group so nameless sliding_window stores take `!track_copies`.
        store_on("GPU", &[80], None, &[1, 2, 3, 4]),
        // Seed a stale nameless namespace on Host for hash 81.
        with(
            nameless("CPU", &[81], None, &[5, 6, 7, 8]),
            "cache_salt",
            json!("stale-salt"),
        ),
        // Re-store hash 81 on Host with unsalted Device parent 80: parent is resolved cross-tier,
        // so the stale nameless namespace on Host must be cleared rather than preserved.
        nameless("CPU", &[81], Some(80), &[5, 6, 7, 8]),
        nameless("CPU", &[82], Some(81), &[9, 10, 11, 12]),
        // Nameless parent on Device carrying a salt must propagate to Host nameless child and
        // replace (not merge with) a stale Host nameless lora_name.
        with(
            nameless("GPU", &[90], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("nameless-dev"),
        ),
        with(
            nameless("CPU", &[91], None, &[5, 6, 7, 8]),
            "lora_name",
            json!("stale-on-91"),
        ),
        nameless("CPU", &[91], Some(90), &[5, 6, 7, 8]),
        nameless("CPU", &[92], Some(91), &[9, 10, 11, 12]),
        // Evicting Device parent 80 before re-storing Host nameless 83 makes parent_unresolved
        // true, so the stale Host nameless salt on 83 is preserved.
        with(
            nameless("CPU", &[83], None, &[5, 6, 7, 8]),
            "cache_salt",
            json!("keep-when-evicted"),
        ),
        remove_on("GPU", &[80]),
        nameless("CPU", &[83], Some(80), &[5, 6, 7, 8]),
        nameless("CPU", &[84], Some(83), &[9, 10, 11, 12]),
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
    let nameless = |medium: &str, hashes: &[i64], parent: Option<i64>, tokens: &[u32]| {
        with(
            with(
                store_on(medium, hashes, parent, tokens),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        )
    };
    let nl = sglang_chain(&[31, 32, 33, 34, 35, 36, 37, 38], 4, None);
    let _ = normalize(
        &mut sgl,
        one(vec![
            nameless("GPU", &[nl[0].1], None, &[31, 32, 33, 34]),
            nameless("CPU", &[nl[1].1], Some(nl[0].1), &[35, 36, 37, 38]),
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
    let nameless = |medium: &str, hashes: &[i64], parent: Option<i64>, tokens: &[u32]| {
        with(
            with(
                store_on(medium, hashes, parent, tokens),
                "group_idx",
                Value::Null,
            ),
            "kv_cache_spec_kind",
            json!("sliding_window"),
        )
    };
    let mut normalizer = Normalizer::new();
    let mut event_id = 0;
    // Batch seq 0: main block 100 on Device with gap-salt.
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
    // Sequence gap clears physical copies and moves hash 100 into Device.gap_namespaces.
    normalizer.clear_gap_blocks(Some(0));
    let after_gap = normalize(
        &mut normalizer,
        one(vec![
            store_on("GPU", &[200], None, &[1, 2, 3, 4]),
            with(
                nameless("CPU", &[101], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("stale-lora"),
            ),
            nameless("CPU", &[101], Some(100), &[5, 6, 7, 8]),
            nameless("CPU", &[102], Some(101), &[9, 10, 11, 12]),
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
