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
fn conflicting_inferred_duplicate_resolutions_and_mismatched_lora_stay_inferred() {
    // 1) Conflicting [h1, h2] in BOTH orders must stay salt_inferred (preserve alt_salt),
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

    // 2) Stale ("other-adapter", "adapter") under [["adapter", "tenant"]] must NOT strip
    // salt_inferred/alt_salt via explicit salt confirmation.
    let (stale_named, _) = normalize_all(vec![one(vec![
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
    let stale_named_child = stored(&stale_named[0].events[3]);
    assert_eq!(stale_named_child.lora_name.as_deref(), Some("adapter"));
    assert_eq!(stale_named_child.cache_salt.as_deref(), Some("tenant"));
}

#[test]
fn local_matching_lora_rejects_contradicting_stale_gap_salt_and_unresolved_nameless_parent_does_not_promote(
) {
    // 1) Resolved stale CPU gap ("adapter", "stale-salt") must NOT disambiguate live GPU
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

    // 2) Unresolved partial nameless parent on CPU must NOT promote fieldless live CPU child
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

#[test]
fn lattice_disambiguates_identical_lora_salt_explicit_alt_salt_late_parent_and_third_tier_evidence()
{
    // Identical confirmed ("adapter", "adapter") replayed under [["adapter"]] stays ("adapter", "adapter"),
    // while ("adapter", "adapter") under [["adapter", "tenant"]] is rejected so child resolves "tenant".
    let (same_key, _) = normalize_all(vec![one(vec![
        with(
            with(
                store_on("CPU", &[901], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("adapter"),
        ),
        with(
            store_on("CPU", &[901], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter"]]),
        ),
        with(
            store_on("CPU", &[902], Some(901), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter"),
        ),
        with(
            store_on("GPU", &[905], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        with(
            with(
                store_on("CPU", &[906], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            "cache_salt",
            json!("adapter"),
        ),
        store_on("CPU", &[906], Some(905), &[5, 6, 7, 8]),
        with(
            store_on("CPU", &[907], Some(906), &[9, 10, 11, 12]),
            "lora_name",
            json!("adapter"),
        ),
    ])]);
    assert_eq!(
        stored(&same_key[0].events[2]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&same_key[0].events[2]).cache_salt.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&same_key[0].events[6]).cache_salt.as_deref(),
        Some("tenant")
    );

    // Unresolved local cache_salt="tenant2" disambiguates [["adapter2", "tenant2"]] -> ("adapter2", "tenant2"),
    // whereas a resolved no-LoRA root (None, "tenant2") in gap_namespaces does not invent LoRA;
    // explicit local cache_salt="adapter2" confirms (None, "adapter2").
    let mut n = Normalizer::new();
    let mut eid = 0;
    let _ = normalize(
        &mut n,
        one(vec![with(
            store_on("CPU", &[915], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("tenant2"),
        )]),
        0,
        &mut eid,
    );
    n.clear_gap_blocks(Some(0));
    let b = normalize(
        &mut n,
        one(vec![
            with(
                store_on("GPU", &[910], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter2", "tenant2"]]),
            ),
            store_on("GPU", &[911], Some(910), &[5, 6, 7, 8]),
            remove_on("GPU", &[910]),
            with(
                store_on("CPU", &[911], Some(910), &[5, 6, 7, 8]),
                "cache_salt",
                json!("tenant2"),
            ),
            store_on("CPU", &[912], Some(911), &[9, 10, 11, 12]),
            with(
                store_on("GPU", &[915], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter2", "tenant2"]]),
            ),
            store_on("CPU", &[916], Some(915), &[5, 6, 7, 8]),
            with(
                store_on("GPU", &[918], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter2", "tenant2"]]),
            ),
            store_on("GPU", &[919], Some(918), &[5, 6, 7, 8]),
            remove_on("GPU", &[918]),
            with(
                store_on("CPU", &[919], Some(918), &[5, 6, 7, 8]),
                "cache_salt",
                json!("adapter2"),
            ),
            store_on("CPU", &[920], Some(919), &[9, 10, 11, 12]),
        ]),
        5,
        &mut eid,
    );
    assert_eq!(stored(&b.events[4]).lora_name.as_deref(), Some("adapter2"));
    assert_eq!(stored(&b.events[4]).cache_salt.as_deref(), Some("tenant2"));
    assert_eq!(stored(&b.events[6]).lora_name, None);
    assert_eq!(stored(&b.events[6]).cache_salt.as_deref(), Some("adapter2"));
    assert_eq!(stored(&b.events[11]).lora_name, None);
    assert_eq!(
        stored(&b.events[11]).cache_salt.as_deref(),
        Some("adapter2")
    );

    // Late-arriving GPU A([["adapter", "tenant"]]) + fieldless CPU B(A) replay preserves "adapter".
    let (late, _) = normalize_all(vec![one(vec![
        with(
            store_on("CPU", &[926], Some(925), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter"),
        ),
        with(
            store_on("GPU", &[925], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        store_on("CPU", &[926], Some(925), &[5, 6, 7, 8]),
        store_on("CPU", &[927], Some(926), &[9, 10, 11, 12]),
    ])]);
    assert_eq!(
        stored(&late[0].events[2]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&late[0].events[2]).cache_salt.as_deref(),
        Some("tenant")
    );
    assert_eq!(
        stored(&late[0].events[3]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&late[0].events[3]).cache_salt.as_deref(),
        Some("tenant")
    );
    let (late_nl, _) = normalize_all(vec![one(vec![
        store_on("GPU", &[924], None, &[1, 2, 3, 4]),
        with(
            nameless_on("CPU", &[929], Some(928), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter"),
        ),
        with(
            store_on("GPU", &[928], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        nameless_on("CPU", &[929], Some(928), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(
        stored(&late_nl[0].events[3]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&late_nl[0].events[3]).cache_salt.as_deref(),
        Some("tenant")
    );

    // Third-tier evidence on CPU disambiguates GPU inferred 931 for DISK child;
    // cross-tier agreement vs conflict on EXTERNAL when CPU and DISK hold evidence.
    let (third, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[930], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter"]]),
        ),
        store_on("GPU", &[931], Some(930), &[5, 6, 7, 8]),
        remove_on("GPU", &[930]),
        with(
            store_on("CPU", &[931], Some(930), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter"),
        ),
        store_on("DISK", &[932], Some(931), &[9, 10, 11, 12]),
        // Cross-tier conflict on 936: CPU has ("adapter", "tenant"), DISK has (None, "adapter").
        with(
            store_on("GPU", &[935], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        store_on("GPU", &[936], Some(935), &[5, 6, 7, 8]),
        remove_on("GPU", &[935]),
        with(
            store_on("CPU", &[936], Some(935), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter"),
        ),
        with(
            store_on("DISK", &[936], Some(935), &[5, 6, 7, 8]),
            "cache_salt",
            json!("adapter"),
        ),
        store_on("REMOTE", &[937], Some(936), &[9, 10, 11, 12]),
    ])]);
    assert_eq!(
        stored(&third[0].events[4]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(stored(&third[0].events[4]).cache_salt, None);
    assert_eq!(stored(&third[0].events[10]).lora_name, None);
    assert_eq!(
        stored(&third[0].events[10]).cache_salt.as_deref(),
        Some("adapter")
    );
}

#[test]
fn eviction_transfer_gap_superseding_chain_partial_fold_and_resolved_nameless_priority() {
    use crate::engine_hash::{vllm_block, vllm_event_int, VllmExtraKey};

    // Eviction transfer: GPU A -> GPU B(A) -> remove GPU A -> CPU B(A) -> remove GPU B -> CPU C(B)
    // preserves both salt and hash_unverifiable == 0 for C, plus partial/inferred transfer checks.
    let d_a = vllm_block(
        None,
        &[1, 2, 3, 4],
        Some(&[VllmExtraKey::CacheSalt("salt-ev".to_string())]),
    );
    let d_b = vllm_block(Some(&d_a), &[5, 6, 7, 8], None);
    let d_c = vllm_block(Some(&d_b), &[9, 10, 11, 12], None);
    let (a, b, c) = (
        vllm_event_int(&d_a),
        vllm_event_int(&d_b),
        vllm_event_int(&d_c),
    );
    let mut ev = Normalizer::with_hash_check(EngineHash::VllmSha256Cbor);
    let mut eid = 0;
    let ev_batch = normalize(
        &mut ev,
        one(vec![
            with(
                store_on("GPU", &[a], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["salt-ev"]]),
            ),
            store_on("GPU", &[b], Some(a), &[5, 6, 7, 8]),
            remove_on("GPU", &[a]),
            store_on("CPU", &[b], Some(a), &[5, 6, 7, 8]),
            remove_on("GPU", &[b]),
            store_on("CPU", &[c], Some(b), &[9, 10, 11, 12]),
        ]),
        0,
        &mut eid,
    );
    assert_eq!(
        stored(&ev_batch.events[5]).cache_salt.as_deref(),
        Some("salt-ev")
    );
    assert_eq!(
        (
            ev.counts().hash_checked,
            ev.counts().hash_mismatch,
            ev.counts().hash_unverifiable
        ),
        (3, 0, 1)
    );
    // Unsalted eviction digest transfer (ns == None, digest == Some).
    let u_a = vllm_block(None, &[21, 22, 23, 24], None);
    let u_b = vllm_block(Some(&u_a), &[25, 26, 27, 28], None);
    let u_c = vllm_block(Some(&u_b), &[29, 30, 31, 32], None);
    let (ua, ub, uc) = (
        vllm_event_int(&u_a),
        vllm_event_int(&u_b),
        vllm_event_int(&u_c),
    );
    let _ = normalize(
        &mut ev,
        one(vec![
            store_on("GPU", &[ua], None, &[21, 22, 23, 24]),
            store_on("GPU", &[ub], Some(ua), &[25, 26, 27, 28]),
            remove_on("GPU", &[ua]),
            store_on("CPU", &[ub], Some(ua), &[25, 26, 27, 28]),
            remove_on("GPU", &[ub]),
            store_on("CPU", &[uc], Some(ub), &[29, 30, 31, 32]),
        ]),
        1,
        &mut eid,
    );
    assert_eq!(
        (
            ev.counts().hash_checked,
            ev.counts().hash_mismatch,
            ev.counts().hash_unverifiable
        ),
        (6, 0, 2)
    );

    // Partial & inferred eviction transfer: compatible partial promotes, inferred disambiguates,
    // contradicting local lora or salt does not get clobbered.
    let (ev_part, _) = normalize_all(vec![one(vec![
        with(
            with(
                store_on("GPU", &[940], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-p"),
            ),
            "cache_salt",
            json!("salt-p"),
        ),
        with(
            store_on("CPU", &[940], Some(999_940), &[1, 2, 3, 4]),
            "lora_name",
            json!("adapter-p"),
        ),
        remove_on("GPU", &[940]),
        store_on("CPU", &[941], Some(940), &[5, 6, 7, 8]),
        with(
            store_on("GPU", &[942], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter-q", "tenant-q"]]),
        ),
        with(
            store_on("CPU", &[942], Some(999_942), &[1, 2, 3, 4]),
            "lora_name",
            json!("adapter-q"),
        ),
        remove_on("GPU", &[942]),
        store_on("CPU", &[943], Some(942), &[5, 6, 7, 8]),
        with(
            with(
                store_on("GPU", &[944], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-r"),
            ),
            "cache_salt",
            json!("salt-r"),
        ),
        with(
            store_on("CPU", &[944], Some(999_944), &[1, 2, 3, 4]),
            "lora_name",
            json!("other-r"),
        ),
        remove_on("GPU", &[944]),
        store_on("CPU", &[945], Some(944), &[5, 6, 7, 8]),
        with(
            with(
                store_on("GPU", &[946], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-s"),
            ),
            "cache_salt",
            json!("salt-s"),
        ),
        with(
            store_on("CPU", &[946], Some(999_946), &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt-s"),
        ),
        remove_on("GPU", &[946]),
        store_on("CPU", &[947], Some(946), &[5, 6, 7, 8]),
        with(
            with(
                store_on("GPU", &[948], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-t"),
            ),
            "cache_salt",
            json!("salt-t"),
        ),
        with(
            store_on("CPU", &[948], Some(999_948), &[1, 2, 3, 4]),
            "cache_salt",
            json!("other-t"),
        ),
        remove_on("GPU", &[948]),
        store_on("CPU", &[949], Some(948), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(
        stored(&ev_part[0].events[3]).cache_salt.as_deref(),
        Some("salt-p")
    );
    assert_eq!(
        stored(&ev_part[0].events[7]).lora_name.as_deref(),
        Some("adapter-q")
    );
    assert_eq!(
        stored(&ev_part[0].events[7]).cache_salt.as_deref(),
        Some("tenant-q")
    );
    assert_eq!(
        stored(&ev_part[0].events[11]).lora_name.as_deref(),
        Some("other-r")
    );
    assert_eq!(stored(&ev_part[0].events[11]).cache_salt, None);
    assert_eq!(
        stored(&ev_part[0].events[15]).lora_name.as_deref(),
        Some("adapter-s")
    );
    assert_eq!(stored(&ev_part[0].events[19]).lora_name, None);
    assert_eq!(
        stored(&ev_part[0].events[19]).cache_salt.as_deref(),
        Some("other-t")
    );

    // Gap superseding across second clear_gap_blocks + simultaneous salted/unsalted across gap.
    let mut g = Normalizer::new();
    let mut gid = 0;
    let _ = normalize(
        &mut g,
        one(vec![with(
            store_on("GPU", &[950], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("stale-pre-gap"),
        )]),
        0,
        &mut gid,
    );
    g.clear_gap_blocks(Some(0));
    let _ = normalize(
        &mut g,
        one(vec![
            store_on("CPU", &[950], None, &[1, 2, 3, 4]),
            with(
                store_on("GPU", &[951], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("dev-951"),
            ),
            store_on("CPU", &[951], None, &[1, 2, 3, 4]),
            with(
                store_on("GPU", &[952], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("dev-952"),
            ),
            store_on("CPU", &[952], Some(999_952), &[1, 2, 3, 4]),
        ]),
        5,
        &mut gid,
    );
    g.clear_gap_blocks(Some(0));
    let after2 = normalize(
        &mut g,
        one(vec![
            store_on("CPU", &[955], Some(950), &[5, 6, 7, 8]),
            store_on("CPU", &[956], Some(951), &[5, 6, 7, 8]),
            store_on("CPU", &[957], Some(952), &[5, 6, 7, 8]),
        ]),
        10,
        &mut gid,
    );
    assert_eq!(stored(&after2.events[0]).cache_salt, None);
    assert_eq!(stored(&after2.events[1]).cache_salt, None);
    assert_eq!(
        stored(&after2.events[2]).cache_salt.as_deref(),
        Some("dev-952")
    );

    // Chain-wide partial fold upgrades [961, 964] forwarded event and resolves 964 over GPU gap;
    // conflicting [965, 966] keeps forwarded event partial while resolving each hash individually.
    let mut cp = Normalizer::new();
    let mut cpid = 0;
    let _ = normalize(
        &mut cp,
        one(vec![with(
            with(
                store_on("GPU", &[964], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("old-lora"),
            ),
            "cache_salt",
            json!("old-salt"),
        )]),
        0,
        &mut cpid,
    );
    cp.clear_gap_blocks(Some(0));
    let chain_p = normalize(
        &mut cp,
        one(vec![
            with(
                store_on("CPU", &[961], Some(999_960), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-c"),
            ),
            with(
                store_on("CPU", &[961, 964], Some(999_960), &[1, 2, 3, 4, 5, 6, 7, 8]),
                "cache_salt",
                json!("salt-c"),
            ),
            store_on("GPU", &[968], Some(964), &[9, 10, 11, 12]),
            with(
                store_on("CPU", &[965], Some(999_960), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-x"),
            ),
            with(
                store_on("CPU", &[966], Some(999_960), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter-y"),
            ),
            with(
                store_on("CPU", &[965, 966], Some(999_960), &[1, 2, 3, 4, 5, 6, 7, 8]),
                "cache_salt",
                json!("salt-xy"),
            ),
            store_on("GPU", &[969], Some(965), &[9, 10, 11, 12]),
            store_on("GPU", &[970], Some(966), &[13, 14, 15, 16]),
            // Nameless chain-wide partial fold on [971, 974].
            with(
                nameless_on("CPU", &[971], Some(999_970), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-nl"),
            ),
            with(
                nameless_on("CPU", &[971, 974], Some(999_970), &[1, 2, 3, 4, 5, 6, 7, 8]),
                "cache_salt",
                json!("salt-nl"),
            ),
            nameless_on("GPU", &[975], Some(974), &[9, 10, 11, 12]),
        ]),
        5,
        &mut cpid,
    );
    assert_eq!(
        stored(&chain_p.events[1]).lora_name.as_deref(),
        Some("adapter-c")
    );
    assert_eq!(
        stored(&chain_p.events[1]).cache_salt.as_deref(),
        Some("salt-c")
    );
    assert_eq!(
        stored(&chain_p.events[2]).lora_name.as_deref(),
        Some("adapter-c")
    );
    assert_eq!(
        stored(&chain_p.events[2]).cache_salt.as_deref(),
        Some("salt-c")
    );
    assert_eq!(stored(&chain_p.events[5]).lora_name, None);
    assert_eq!(
        stored(&chain_p.events[6]).lora_name.as_deref(),
        Some("adapter-x")
    );
    assert_eq!(
        stored(&chain_p.events[7]).lora_name.as_deref(),
        Some("adapter-y")
    );
    assert_eq!(
        stored(&chain_p.events[9]).lora_name.as_deref(),
        Some("adapter-nl")
    );
    assert_eq!(
        stored(&chain_p.events[10]).lora_name.as_deref(),
        Some("adapter-nl")
    );
    assert_eq!(
        stored(&chain_p.events[10]).cache_salt.as_deref(),
        Some("salt-nl")
    );

    // Resolved nameless_namespaces beats same-tier unresolved gap_namespaces.
    let mut rn = Normalizer::new();
    let mut rnid = 0;
    let _ = normalize(
        &mut rn,
        one(vec![with(
            store_on("CPU", &[980], Some(999_980), &[1, 2, 3, 4]),
            "lora_name",
            json!("unresolved-gap"),
        )]),
        0,
        &mut rnid,
    );
    rn.clear_gap_blocks(Some(0));
    let rn_out = normalize(
        &mut rn,
        one(vec![
            store_on("GPU", &[989], None, &[1, 2, 3, 4]),
            with(
                nameless_on("CPU", &[980], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("resolved-nl"),
            ),
            store_on("CPU", &[981], Some(980), &[5, 6, 7, 8]),
        ]),
        5,
        &mut rnid,
    );
    assert_eq!(
        stored(&rn_out.events[2]).cache_salt.as_deref(),
        Some("resolved-nl")
    );
    assert_eq!(stored(&rn_out.events[2]).lora_name, None);
}

#[test]
fn eviction_does_not_clobber_resolved_unsalted_peer_and_unresolved_partial_parent_stays_unresolved()
{
    let (ev_keep, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[990], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("gpu-salt"),
        ),
        store_on("CPU", &[990], None, &[1, 2, 3, 4]),
        remove_on("GPU", &[990]),
        store_on("CPU", &[991], Some(990), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(stored(&ev_keep[0].events[3]).cache_salt, None);

    let mut n = Normalizer::new();
    let mut eid = 0;
    let _ = normalize(
        &mut n,
        one(vec![with(
            with(
                store_on("GPU", &[996], None, &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter-u"),
            ),
            "cache_salt",
            json!("gap-996"),
        )]),
        0,
        &mut eid,
    );
    n.clear_gap_blocks(Some(0));
    let post = normalize(
        &mut n,
        one(vec![
            with(
                store_on("CPU", &[995], Some(999_995), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-u"),
            ),
            store_on("CPU", &[996], Some(995), &[5, 6, 7, 8]),
            store_on("GPU", &[997], Some(996), &[9, 10, 11, 12]),
        ]),
        5,
        &mut eid,
    );
    assert_eq!(
        stored(&post.events[2]).cache_salt.as_deref(),
        Some("gap-996")
    );
}

#[test]
fn stale_gap_and_nameless_entries_never_override_fresh_inferred_roots_or_explicit_children() {
    // Single-tier post-gap fresh inferred root [["adapter", "tenant"]] must keep alt_salt.
    let mut n1 = Normalizer::new();
    let mut eid = 0;
    let _ = normalize(
        &mut n1,
        one(vec![with(
            store_on("GPU", &[1001], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("adapter"),
        )]),
        0,
        &mut eid,
    );
    n1.clear_gap_blocks(Some(0));
    let b1 = normalize(
        &mut n1,
        one(vec![
            with(
                store_on("GPU", &[1001], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            with(
                store_on("GPU", &[1002], Some(1001), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
        ]),
        5,
        &mut eid,
    );
    assert_eq!(stored(&b1.events[1]).lora_name.as_deref(), Some("adapter"));
    assert_eq!(stored(&b1.events[1]).cache_salt.as_deref(), Some("tenant"));

    // Single-tier superseded nameless entry must NOT corrupt fresh live root.
    let (nl_root, _) = normalize_all(vec![one(vec![
        store_on("GPU", &[1009], None, &[1, 2, 3, 4]),
        with(
            nameless_on("GPU", &[1010], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("adapter"),
        ),
        with(
            store_on("GPU", &[1010], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter", "tenant"]]),
        ),
        with(
            store_on("GPU", &[1011], Some(1010), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter"),
        ),
    ])]);
    assert_eq!(
        stored(&nl_root[0].events[3]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&nl_root[0].events[3]).cache_salt.as_deref(),
        Some("tenant")
    );

    // Cross-tier stale CPU.gap_namespaces must NOT override live GPU inferred root for
    // explicit-lora, explicit-salt, or fieldless GPU children; child repeating inferred extra_keys
    // still inherits matching local lora on CPU.
    let mut n2 = Normalizer::new();
    let mut eid2 = 0;
    let _ = normalize(
        &mut n2,
        one(vec![
            with(
                store_on("CPU", &[1020], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("adapter"),
            ),
            with(
                with(
                    store_on("CPU", &[1025], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("tenant"),
            ),
        ]),
        0,
        &mut eid2,
    );
    n2.clear_gap_blocks(Some(0));
    let b2 = normalize(
        &mut n2,
        one(vec![
            with(
                store_on("GPU", &[1020], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            with(
                store_on("GPU", &[1021], Some(1020), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            store_on("GPU", &[1022], Some(1020), &[9, 10, 11, 12]),
            with(
                store_on("GPU", &[1023], Some(1022), &[13, 14, 15, 16]),
                "lora_name",
                json!("adapter"),
            ),
            with(
                store_on("GPU", &[1025], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            with(
                store_on("CPU", &[1026], Some(1025), &[5, 6, 7, 8]),
                "cache_salt",
                json!("adapter"),
            ),
            with(
                store_on("CPU", &[1027], Some(1025), &[9, 10, 11, 12]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
        ]),
        5,
        &mut eid2,
    );
    assert_eq!(stored(&b2.events[1]).cache_salt.as_deref(), Some("tenant"));
    assert_eq!(stored(&b2.events[3]).cache_salt.as_deref(), Some("tenant"));
    assert_eq!(stored(&b2.events[5]).lora_name, None);
    assert_eq!(stored(&b2.events[5]).cache_salt.as_deref(), Some("adapter"));
    assert_eq!(stored(&b2.events[6]).lora_name.as_deref(), Some("adapter"));
    assert_eq!(stored(&b2.events[6]).cache_salt.as_deref(), Some("tenant"));
}

#[test]
fn unresolved_sync_nameless_gap_unsalted_and_inferred_or_unsalted_eviction_transfers() {
    // Partial unresolved replay onto a resolved unsalted CPU root marks CPU unresolved, so
    // GPU.gap_namespaces wins and evicting CPU does not falsely resolve a DISK peer.
    let mut resync = Normalizer::new();
    let mut resync_id = 0;
    let _ = normalize(
        &mut resync,
        one(vec![with(
            with(
                store_on("GPU", &[1030], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-sync"),
            ),
            "cache_salt",
            json!("salt-sync"),
        )]),
        0,
        &mut resync_id,
    );
    resync.clear_gap_blocks(Some(0));
    let resync_batch = normalize(
        &mut resync,
        one(vec![
            store_on("CPU", &[1030], None, &[1, 2, 3, 4]),
            with(
                store_on("CPU", &[1030], Some(999_030), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter-sync"),
            ),
            store_on("DISK", &[1030], Some(999_030), &[1, 2, 3, 4]),
            remove_on("CPU", &[1030]),
            store_on("DISK", &[1031], Some(1030), &[5, 6, 7, 8]),
        ]),
        5,
        &mut resync_id,
    );
    assert_eq!(
        stored(&resync_batch.events[4]).cache_salt.as_deref(),
        Some("salt-sync")
    );

    // clear_gap_blocks records None for resolved unsalted CPU root against GPU nameless salt.
    let mut nameless_gap = Normalizer::new();
    let mut nameless_gap_id = 0;
    let _ = normalize(
        &mut nameless_gap,
        one(vec![
            store_on("GPU", &[1049], None, &[1, 2, 3, 4]),
            with(
                nameless_on("GPU", &[1040], None, &[1, 2, 3, 4]),
                "cache_salt",
                json!("nameless-salt"),
            ),
            store_on("CPU", &[1040], None, &[1, 2, 3, 4]),
        ]),
        0,
        &mut nameless_gap_id,
    );
    nameless_gap.clear_gap_blocks(Some(0));
    let nameless_gap_batch = normalize(
        &mut nameless_gap,
        one(vec![store_on("CPU", &[1041], Some(1040), &[5, 6, 7, 8])]),
        5,
        &mut nameless_gap_id,
    );
    assert_eq!(stored(&nameless_gap_batch.events[0]).cache_salt, None);

    // Inferred-onto-inferred, explicit-onto-inferred, and resolved-unsalted eviction transfers.
    let mut transfer = Normalizer::new();
    let mut transfer_id = 0;
    let _ = normalize(
        &mut transfer,
        one(vec![
            with(
                store_on("DISK", &[1051], None, &[5, 6, 7, 8]),
                "cache_salt",
                json!("stale-disk"),
            ),
            with(
                store_on("DISK", &[1061], None, &[5, 6, 7, 8]),
                "cache_salt",
                json!("stale-gap-unsalted"),
            ),
            with(
                store_on("DISK", &[1065], None, &[5, 6, 7, 8]),
                "cache_salt",
                json!("stale-gap-partial"),
            ),
            with(
                store_on("DISK", &[1071], None, &[5, 6, 7, 8]),
                "cache_salt",
                json!("stale-gap-exp-inf"),
            ),
        ]),
        0,
        &mut transfer_id,
    );
    transfer.clear_gap_blocks(Some(0));
    let transfer_batch = normalize(
        &mut transfer,
        one(vec![
            with(
                store_on("GPU", &[1050], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter-i", "tenant-i"]]),
            ),
            store_on("GPU", &[1051], Some(1050), &[5, 6, 7, 8]),
            remove_on("GPU", &[1050]),
            with(
                store_on("CPU", &[1051], Some(1050), &[5, 6, 7, 8]),
                "extra_keys",
                json!([["adapter-i"]]),
            ),
            remove_on("GPU", &[1051]),
            with(
                store_on("CPU", &[1052], Some(1051), &[9, 10, 11, 12]),
                "lora_name",
                json!("adapter-i"),
            ),
            // Mismatched inferred key on CPU stays untouched on GPU eviction.
            with(
                store_on("GPU", &[1055], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter-i", "tenant-i"]]),
            ),
            with(
                store_on("CPU", &[1055], Some(999_055), &[1, 2, 3, 4]),
                "extra_keys",
                json!([["other-i"]]),
            ),
            remove_on("GPU", &[1055]),
            store_on("CPU", &[1056], Some(1055), &[5, 6, 7, 8]),
            // Resolved-unsalted GPU eviction transfers resolved status to empty CPU copy
            // (blocking stale DISK gap) but NOT to a partial-LoRA CPU copy.
            store_on("GPU", &[1060], None, &[1, 2, 3, 4]),
            store_on("GPU", &[1061], Some(1060), &[5, 6, 7, 8]),
            remove_on("GPU", &[1060]),
            store_on("CPU", &[1061], Some(1060), &[5, 6, 7, 8]),
            remove_on("GPU", &[1061]),
            store_on("CPU", &[1062], Some(1061), &[9, 10, 11, 12]),
            store_on("GPU", &[1065], None, &[5, 6, 7, 8]),
            with(
                store_on("CPU", &[1065], Some(999_065), &[5, 6, 7, 8]),
                "lora_name",
                json!("partial-keep"),
            ),
            remove_on("GPU", &[1065]),
            store_on("CPU", &[1066], Some(1065), &[9, 10, 11, 12]),
            // Explicit ("adapter", "tenant") evicted onto unresolved inferred [["adapter", "tenant"]]
            // promotes CPU copy to resolved ("adapter", "tenant") over stale DISK gap.
            with(
                with(
                    store_on("GPU", &[1070], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("tenant"),
            ),
            store_on("GPU", &[1071], Some(1070), &[5, 6, 7, 8]),
            remove_on("GPU", &[1070]),
            with(
                store_on("CPU", &[1071], Some(1070), &[5, 6, 7, 8]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            remove_on("GPU", &[1071]),
            store_on("CPU", &[1072], Some(1071), &[9, 10, 11, 12]),
            // Explicit LoRA-only ("adapter", None) evicted onto unresolved inferred [["adapter"]].
            with(
                store_on("GPU", &[1074], None, &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter"),
            ),
            with(
                store_on("CPU", &[1074], Some(999_074), &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter"]]),
            ),
            remove_on("GPU", &[1074]),
            store_on("CPU", &[1075], Some(1074), &[5, 6, 7, 8]),
            // False clobber rejection: ("other-adapter", "adapter") onto [["adapter", "tenant"]]
            // must preserve alt_salt="tenant" on CPU rather than clobbering.
            with(
                with(
                    store_on("GPU", &[1078], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("other-adapter"),
                ),
                "cache_salt",
                json!("adapter"),
            ),
            with(
                store_on("CPU", &[1078], Some(999_078), &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            remove_on("GPU", &[1078]),
            with(
                store_on("CPU", &[1079], Some(1078), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
            // Contradicting alt_salt: GPU [["adapter", "tenant-a"]] evicted onto CPU
            // [["adapter", "tenant-b"]] must NOT overwrite CPU's tenant-b.
            with(
                store_on("GPU", &[1082], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant-a"]]),
            ),
            with(
                store_on("CPU", &[1082], Some(999_082), &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant-b"]]),
            ),
            remove_on("GPU", &[1082]),
            with(
                store_on("CPU", &[1083], Some(1082), &[5, 6, 7, 8]),
                "lora_name",
                json!("adapter"),
            ),
        ]),
        5,
        &mut transfer_id,
    );
    assert_eq!(
        stored(&transfer_batch.events[5]).lora_name.as_deref(),
        Some("adapter-i")
    );
    assert_eq!(
        stored(&transfer_batch.events[5]).cache_salt.as_deref(),
        Some("tenant-i")
    );
    assert_eq!(
        stored(&transfer_batch.events[9]).cache_salt.as_deref(),
        Some("other-i")
    );
    assert_eq!(stored(&transfer_batch.events[15]).cache_salt, None);
    assert_eq!(
        stored(&transfer_batch.events[19]).cache_salt.as_deref(),
        Some("stale-gap-partial")
    );
    assert_eq!(
        stored(&transfer_batch.events[25]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&transfer_batch.events[25]).cache_salt.as_deref(),
        Some("tenant")
    );
    assert_eq!(
        stored(&transfer_batch.events[29]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(stored(&transfer_batch.events[29]).cache_salt, None);
    assert_eq!(
        stored(&transfer_batch.events[33]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&transfer_batch.events[33]).cache_salt.as_deref(),
        Some("tenant")
    );
    assert_eq!(
        stored(&transfer_batch.events[37]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&transfer_batch.events[37]).cache_salt.as_deref(),
        Some("tenant-b")
    );
}

#[test]
fn monotonic_join_empty_batch_spill_persisted_confirmation_and_gap_unsalted_parent() {
    use crate::engine_hash::{
        sglang_chain, sglang_salt_seed, vllm_block, vllm_event_int, VllmExtraKey,
    };

    // 1) Child carrying explicit cache_salt still recovers missing lora_name from disambiguated
    // inferred parent when the salt matches (never overwriting the explicit cache_salt).
    let (explicit_child_salt, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[1100], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["adapter2", "tenant2"]]),
        ),
        store_on("GPU", &[1101], Some(1100), &[5, 6, 7, 8]),
        remove_on("GPU", &[1100]),
        with(
            store_on("CPU", &[1101], Some(1100), &[5, 6, 7, 8]),
            "lora_name",
            json!("adapter2"),
        ),
        with(
            store_on("CPU", &[1102], Some(1101), &[9, 10, 11, 12]),
            "cache_salt",
            json!("tenant2"),
        ),
    ])]);
    assert_eq!(
        stored(&explicit_child_salt[0].events[4])
            .lora_name
            .as_deref(),
        Some("adapter2")
    );
    assert_eq!(
        stored(&explicit_child_salt[0].events[4])
            .cache_salt
            .as_deref(),
        Some("tenant2")
    );

    // 2) Multi-tier clear_gap_blocks retains bounded None for resolved unsalted parent CPU A even
    // when no tier currently holds a salted copy of A (so CPU B(A) stays resolved unsalted).
    let mut unsalted_gap = Normalizer::new();
    let mut ug_id = 0;
    let _ = normalize(
        &mut unsalted_gap,
        one(vec![
            with(
                store_on("GPU", &[1110, 1111], None, &[1, 2, 3, 4, 5, 6, 7, 8]),
                "cache_salt",
                json!("stale-gpu-salt"),
            ),
            remove_on("GPU", &[1110]),
            store_on("CPU", &[1110], None, &[1, 2, 3, 4]),
        ]),
        0,
        &mut ug_id,
    );
    unsalted_gap.clear_gap_blocks(Some(0));
    let ug_post = normalize(
        &mut unsalted_gap,
        one(vec![
            store_on("CPU", &[1111], Some(1110), &[5, 6, 7, 8]),
            store_on("CPU", &[1112], Some(1111), &[9, 10, 11, 12]),
        ]),
        5,
        &mut ug_id,
    );
    assert_eq!(stored(&ug_post.events[1]).cache_salt, None);

    // 3) Repeated partial stores with missing parent share one Arc across hashes (zero per-hash clones).
    let mut shared = Normalizer::new();
    let mut sh_id = 0;
    let hashes: Vec<i64> = (1120..1128).collect();
    let toks: Vec<u32> = (1..=32).collect();
    let big_salt = "s".repeat(1024);
    for seq in 0..2u64 {
        let _ = normalize(
            &mut shared,
            one(vec![with(
                store_on("CPU", &hashes, Some(999_120), &toks),
                "cache_salt",
                json!(big_salt),
            )]),
            seq,
            &mut sh_id,
        );
    }
    let cpu_ns = &shared.ranks[&0].tiers[&(KvCacheTier::Host as i32)].namespaces;
    let first_arc = &cpu_ns[&hashes[0]];
    for &h in &hashes[1..] {
        assert!(
            Arc::ptr_eq(first_arc, &cpu_ns[&h]),
            "repeated partial store must share one Arc across all hashes"
        );
    }

    // 4) Unresolved non-root spill carrying extra_keys=[["adapter"]] (alt_salt=None) is promoted
    // when evicted GPU copy confirms ("adapter", "tenant") over stale DISK gap.
    let mut non_root_inf = Normalizer::new();
    let mut nri_id = 0;
    let _ = normalize(
        &mut non_root_inf,
        one(vec![with(
            store_on("DISK", &[1131], None, &[5, 6, 7, 8]),
            "cache_salt",
            json!("stale-disk-1131"),
        )]),
        0,
        &mut nri_id,
    );
    non_root_inf.clear_gap_blocks(Some(0));
    let nri_post = normalize(
        &mut non_root_inf,
        one(vec![
            with(
                with(
                    store_on("GPU", &[1130], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("tenant"),
            ),
            store_on("GPU", &[1131], Some(1130), &[5, 6, 7, 8]),
            remove_on("GPU", &[1130]),
            with(
                store_on("CPU", &[1131], Some(1130), &[5, 6, 7, 8]),
                "extra_keys",
                json!([["adapter"]]),
            ),
            remove_on("GPU", &[1131]),
            store_on("CPU", &[1132], Some(1131), &[9, 10, 11, 12]),
        ]),
        5,
        &mut nri_id,
    );
    assert_eq!(
        stored(&nri_post.events[5]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&nri_post.events[5]).cache_salt.as_deref(),
        Some("tenant")
    );

    // 5) Batched empty-incoming CPU [b, c](a) spill after GPU a eviction recovers GPU b's salt for
    // both b and c, the forwarded event, and subsequent children of c even after GPU b eviction.
    let d_a = vllm_block(
        None,
        &[1, 2, 3, 4],
        Some(&[VllmExtraKey::CacheSalt("salt-batch".to_string())]),
    );
    let d_b = vllm_block(Some(&d_a), &[5, 6, 7, 8], None);
    let d_c = vllm_block(Some(&d_b), &[9, 10, 11, 12], None);
    let (va, vb, vc) = (
        vllm_event_int(&d_a),
        vllm_event_int(&d_b),
        vllm_event_int(&d_c),
    );
    let (batched_spill, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[va], None, &[1, 2, 3, 4]),
            "extra_keys",
            json!([["salt-batch"]]),
        ),
        store_on("GPU", &[vb], Some(va), &[5, 6, 7, 8]),
        remove_on("GPU", &[va]),
        store_on("CPU", &[vb, vc], Some(va), &[5, 6, 7, 8, 9, 10, 11, 12]),
        remove_on("GPU", &[vb]),
        store_on("CPU", &[1140], Some(vc), &[13, 14, 15, 16]),
    ])]);
    assert_eq!(
        stored(&batched_spill[0].events[3]).cache_salt.as_deref(),
        Some("salt-batch")
    );
    assert_eq!(
        stored(&batched_spill[0].events[5]).cache_salt.as_deref(),
        Some("salt-batch")
    );

    // 6) Monotonic compatible-field join: [A, B](P, lora) -> A(P, salt) -> [A, B, C](P, lora)
    // joins A=("adapter", "tenant") with B=("adapter", None) for forwarded chain and C's children.
    let (mono, _) = normalize_all(vec![one(vec![
        with(
            store_on(
                "CPU",
                &[1150, 1151],
                Some(999_150),
                &[1, 2, 3, 4, 5, 6, 7, 8],
            ),
            "lora_name",
            json!("adapter"),
        ),
        with(
            store_on("CPU", &[1150], Some(999_150), &[1, 2, 3, 4]),
            "cache_salt",
            json!("tenant"),
        ),
        with(
            store_on(
                "CPU",
                &[1150, 1151, 1152],
                Some(999_150),
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            ),
            "lora_name",
            json!("adapter"),
        ),
        store_on("CPU", &[1153], Some(1152), &[13, 14, 15, 16]),
    ])]);
    assert_eq!(
        stored(&mono[0].events[2]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&mono[0].events[2]).cache_salt.as_deref(),
        Some("tenant")
    );
    assert_eq!(
        stored(&mono[0].events[3]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(
        stored(&mono[0].events[3]).cache_salt.as_deref(),
        Some("tenant")
    );

    // 7) Persisted confirmation on peer inferred root survives both CPU eviction and clear_gap_blocks.
    let mut persist = Normalizer::new();
    let mut p_id = 0;
    let p0 = normalize(
        &mut persist,
        one(vec![
            with(
                store_on("GPU", &[1160], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            with(
                with(
                    store_on("CPU", &[1160], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("tenant"),
            ),
            remove_on("CPU", &[1160]),
            store_on("GPU", &[1161], Some(1160), &[5, 6, 7, 8]),
        ]),
        0,
        &mut p_id,
    );
    assert_eq!(stored(&p0.events[3]).lora_name.as_deref(), Some("adapter"));
    assert_eq!(stored(&p0.events[3]).cache_salt.as_deref(), Some("tenant"));
    persist.clear_gap_blocks(Some(0));
    let p1 = normalize(
        &mut persist,
        one(vec![store_on("GPU", &[1162], Some(1160), &[9, 10, 11, 12])]),
        5,
        &mut p_id,
    );
    assert_eq!(stored(&p1.events[0]).lora_name.as_deref(), Some("adapter"));
    assert_eq!(stored(&p1.events[0]).cache_salt.as_deref(), Some("tenant"));

    // 8) Evicting a hash-matching digest from CPU replaces GPU's mismatched digest so DISK child verifies.
    let seed = sglang_salt_seed("tenant-ev-dig");
    let chain = sglang_chain(&[61, 62, 63, 64, 65, 66, 67, 68], 4, Some(&seed));
    let (h0, h1) = (chain[0].1, chain[1].1);
    let mut dig = Normalizer::with_hash_check(EngineHash::Sglang);
    let mut d_id = 0;
    let _ = normalize(
        &mut dig,
        one(vec![
            with(
                store_on("CPU", &[h0], None, &[61, 62, 63, 64]),
                "cache_salt",
                json!("tenant-ev-dig"),
            ),
            store_on("GPU", &[h0], None, &[99, 99, 99, 99]),
            remove_on("CPU", &[h0]),
            store_on("DISK", &[h1], Some(h0), &[65, 66, 67, 68]),
        ]),
        0,
        &mut d_id,
    );
    assert_eq!(
        (
            dig.counts().hash_checked,
            dig.counts().hash_mismatch,
            dig.counts().hash_unverifiable
        ),
        (3, 1, 0)
    );
}

#[test]
fn brand_new_confirming_tier_persists_inferred_root_across_gap() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![
            with(
                store_on("GPU", &[1200], None, &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter", "tenant"]]),
            ),
            with(
                with(
                    store_on("CPU", &[1200], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("tenant"),
            ),
        ]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let out = normalize(
        &mut n,
        one(vec![store_on("GPU", &[1201], Some(1200), &[5, 6, 7, 8])]),
        5,
        &mut id,
    );
    assert_eq!(stored(&out.events[0]).lora_name.as_deref(), Some("adapter"));
    assert_eq!(stored(&out.events[0]).cache_salt.as_deref(), Some("tenant"));
}

#[test]
fn unresolved_inferred_and_explicit_partial_join_preserves_gap_namespace() {
    let mut n = Normalizer::new();
    let mut id = 0;
    let _ = normalize(
        &mut n,
        one(vec![
            with(
                with(
                    store_on("DISK", &[1210], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("gap-salt"),
            ),
            with(
                with(
                    store_on("DISK", &[1215], None, &[1, 2, 3, 4]),
                    "lora_name",
                    json!("adapter"),
                ),
                "cache_salt",
                json!("salt-x"),
            ),
        ]),
        0,
        &mut id,
    );
    n.clear_gap_blocks(Some(0));
    let out = normalize(
        &mut n,
        one(vec![
            with(
                store_on("CPU", &[1210], Some(9210), &[1, 2, 3, 4]),
                "extra_keys",
                json!([["adapter"]]),
            ),
            with(
                store_on("CPU", &[1210], Some(9210), &[1, 2, 3, 4]),
                "lora_name",
                json!("adapter"),
            ),
            store_on("CPU", &[1211], Some(1210), &[5, 6, 7, 8]),
            with(
                store_on("CPU", &[1215], Some(9215), &[1, 2, 3, 4]),
                "extra_keys",
                json!([["salt-x"]]),
            ),
            with(
                store_on("CPU", &[1215], Some(9215), &[1, 2, 3, 4]),
                "cache_salt",
                json!("salt-x"),
            ),
            store_on("CPU", &[1216], Some(1215), &[5, 6, 7, 8]),
        ]),
        5,
        &mut id,
    );
    assert_eq!(stored(&out.events[2]).lora_name.as_deref(), Some("adapter"));
    assert_eq!(
        stored(&out.events[2]).cache_salt.as_deref(),
        Some("gap-salt")
    );
    assert_eq!(stored(&out.events[5]).lora_name.as_deref(), Some("adapter"));
    assert_eq!(stored(&out.events[5]).cache_salt.as_deref(), Some("salt-x"));
}

#[test]
fn join_partial_rejects_confirmed_absent_field_contradictions() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[1220], None, &[1, 2, 3, 4]),
            "lora_name",
            json!("adapter"),
        ),
        with(
            store_on("DISK", &[1220], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt"),
        ),
        store_on("CPU", &[1220], Some(9220), &[1, 2, 3, 4]),
        with(
            store_on("GPU", &[1225], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt"),
        ),
        with(
            store_on("CPU", &[1225], Some(9225), &[1, 2, 3, 4]),
            "lora_name",
            json!("adapter"),
        ),
        with(
            store_on("GPU", &[1230], None, &[1, 2, 3, 4]),
            "lora_name",
            json!("adapter"),
        ),
        with(
            store_on("CPU", &[1230], Some(9230), &[1, 2, 3, 4]),
            "cache_salt",
            json!("salt"),
        ),
        remove_on("GPU", &[1230]),
        store_on("CPU", &[1231], Some(1230), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(stored(&out[0].events[2]).lora_name.as_deref(), None);
    assert_eq!(stored(&out[0].events[2]).cache_salt.as_deref(), None);
    assert_eq!(
        stored(&out[0].events[4]).lora_name.as_deref(),
        Some("adapter")
    );
    assert_eq!(stored(&out[0].events[4]).cache_salt.as_deref(), None);
    assert_eq!(stored(&out[0].events[8]).lora_name.as_deref(), None);
    assert_eq!(
        stored(&out[0].events[8]).cache_salt.as_deref(),
        Some("salt")
    );
}

#[test]
fn same_tier_resolved_unsalted_copy_not_overwritten_by_cross_tier_salted_peer() {
    let (out, _) = normalize_all(vec![one(vec![
        with(
            store_on("GPU", &[1240], None, &[1, 2, 3, 4]),
            "cache_salt",
            json!("dev-only-salt"),
        ),
        store_on("CPU", &[1240], None, &[1, 2, 3, 4]),
        store_on("CPU", &[1240], Some(9240), &[1, 2, 3, 4]),
        store_on("CPU", &[1241], Some(1240), &[5, 6, 7, 8]),
    ])]);
    assert_eq!(stored(&out[0].events[2]).lora_name.as_deref(), None);
    assert_eq!(stored(&out[0].events[2]).cache_salt.as_deref(), None);
    assert_eq!(stored(&out[0].events[3]).lora_name.as_deref(), None);
    assert_eq!(stored(&out[0].events[3]).cache_salt.as_deref(), None);
}
