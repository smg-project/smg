use super::*;

fn probe(tokens: &[u32]) -> Probe {
    Probe::new("m", WorkerRole::Single, 16, tokens, 0).unwrap()
}

fn pack(p: &Probe, url: &str) -> Wire {
    Wire {
        tip: p.tip,
        worker: id(blake3::hash(url.as_bytes())),
        sent_ms: now_ms(),
    }
}

fn get(d: &Directory, tokens: &[u32]) -> Option<Hit> {
    d.lookup(&probe(tokens), tokens, 0, 0.6, ["a", "b", "c"].into_iter())
}

#[test]
fn placement_digest_is_always_the_existing_little_endian_delta_hash() {
    let input: Vec<u32> = (0..215_297u32)
        .map(|t| t.wrapping_mul(0xBC34_00FF))
        .collect();
    for size in [
        256, 272, 496, 512, 528, 32_752, 32_768, 32_784, 212_576, 215_296,
    ] {
        let prompt = &input[..size];
        let p = probe(prompt);
        assert_eq!(p.node_hash(), kv_index::hash_token_path(prompt));
        let bytes: Vec<_> = prompt.iter().flat_map(|t| t.to_le_bytes()).collect();
        assert_eq!(p.tip.digest, blake3::hash(&bytes).as_bytes()[..16]);
    }
    assert!(Probe::new("m", WorkerRole::Single, 16, &input[..240], 0).is_none());
    assert!(Probe::new("m", WorkerRole::Single, 16, &input[..256], 16).is_none());
}

#[test]
fn placement_round_trip_rejects_bad_wire_skew_future_delay_and_duplicate() {
    let d = Directory::new();
    let input = vec![3; 4096];
    let p = probe(&input);
    let msg = pack(&p, "grpc://not-on-the-wire");
    let mut blob = bincode::serialize(&msg).unwrap();
    assert_eq!(blob.len(), 73);
    assert!(!blob.windows(7).any(|s| s == b"grpc://"));
    for end in 0..blob.len() {
        assert!(d.receive(&blob[..end]).is_none());
    }
    blob.push(0);
    assert!(d.receive(&blob).is_none());
    blob.pop();
    for i in 0..5 {
        let mut bad = msg;
        match i {
            0 => bad.sent_ms -= MAX_TRANSIT_MS + 1,
            1 => bad.sent_ms += MAX_TRANSIT_MS * 10,
            2 => bad.tip.len += 1,
            3 => bad.tip.scope.page = 0,
            _ => bad.tip.scope.role = 3,
        }
        assert!(d.receive(&bincode::serialize(&bad).unwrap()).is_none());
    }
    assert_eq!(d.receive(&blob), Some((p.node_hash(), 4096)));
    assert_eq!(d.receive(&blob), None);
    let h = d
        .lookup(&p, &input, 0, 0.6, ["grpc://not-on-the-wire"].into_iter())
        .unwrap();
    assert_eq!(h.origin(Some("grpc://not-on-the-wire")), Some("peer"));
    assert_eq!(h.units, 4096);
    assert!(get(&d, &input).is_none(), "no fabricated URL");
}

#[test]
fn placement_crosses_band_but_never_trusts_the_band_alone() {
    let d = Directory::new();
    let mut tokens = vec![55; 32_784];
    d.record(&probe(&tokens[..32_752]), "a", None);
    assert_eq!(get(&d, &tokens).unwrap().units, 32_752);
    tokens[32_751] += 1;
    assert!(get(&d, &tokens).is_none());
    tokens[32_751] -= 1;
    tokens[32_752] += 1;
    assert_eq!(get(&d, &tokens).unwrap().units, 32_752);
    assert!(get(&d, &tokens[..32_736]).is_none());
}

#[test]
fn placement_low_threshold_finds_verified_eligible_tips_across_bands() {
    let d = Directory::new();
    let mut tokens = vec![42; 2048];
    d.record(&probe(&tokens[..256]), "b", None);
    d.record(&probe(&tokens[..768]), "a", None);
    d.record(&probe(&tokens[..1536]), "c", None);
    let lookup = |input: &[u32], threshold| {
        d.lookup(&probe(input), input, 0, threshold, ["a", "b"].into_iter())
    };
    let hit = lookup(&tokens, 0.25).unwrap();
    assert_eq!(hit.units, 768);
    assert_eq!(hit.holders, [TenantId::from("a")]);
    assert!(lookup(&tokens, 0.375).is_none());
    tokens[767] += 1;
    assert!(lookup(&tokens, 0.25).is_none());
    assert_eq!(lookup(&tokens, 0.0).unwrap().units, 256);
}

#[test]
fn placement_low_threshold_excludes_marker_and_counts_partial_page() {
    let d = Directory::new();
    let input = vec![23; 3025];
    let p = Probe::new("m", WorkerRole::Single, 16, &input[..768], 16).unwrap();
    let q = Probe::new("m", WorkerRole::Single, 16, &input[..3024], 16).unwrap();
    d.record(&p, "a", None);
    let threshold = 752.0 / 3009.0;
    assert_eq!(
        d.lookup(&q, &input[..3024], 16, threshold, ["a"].into_iter())
            .unwrap()
            .units,
        752
    );
    assert!(d
        .lookup(&q, &input, 16, threshold, ["a"].into_iter())
        .is_none());
}

#[test]
fn placement_scope_includes_model_role_page_and_the_full_marked_prefix() {
    let d = Directory::new();
    let mut tokens = vec![101; 4096];
    let p = Probe::new("m", WorkerRole::Prefill, 16, &tokens, 16).unwrap();
    d.record(&p, "b", None);
    for (model, role, page) in [
        ("m", WorkerRole::Single, 16),
        ("m", WorkerRole::Decode, 16),
        ("m2", WorkerRole::Prefill, 16),
        ("m", WorkerRole::Prefill, 32),
    ] {
        let q = Probe::new(model, role, page, &tokens, 16).unwrap();
        assert!(d.lookup(&q, &tokens, 16, 0.6, ["b"].into_iter()).is_none());
    }
    let hit = d.lookup(&p, &tokens, 16, 0.6, ["b"].into_iter()).unwrap();
    assert_eq!(hit.units, 4080);
    tokens[1] += 1;
    let other = Probe::new("m", WorkerRole::Prefill, 16, &tokens, 16).unwrap();
    assert!(d
        .lookup(&other, &tokens, 16, 0.6, ["b"].into_iter())
        .is_none());
}

#[test]
fn placement_strict_threshold_excludes_marker_and_includes_partial_input_page() {
    let d = Directory::new();
    let input = vec![23; 1617];
    let p = Probe::new("m", WorkerRole::Single, 16, &input[..976], 16).unwrap();
    let q = Probe::new("m", WorkerRole::Single, 16, &input[..1616], 16).unwrap();
    d.record(&p, "a", None);
    for len in [1616, 1617] {
        assert!(d
            .lookup(&q, &input[..len], 16, 0.6, ["a"].into_iter())
            .is_none());
    }
    let r = Probe::new("m", WorkerRole::Single, 16, &input[..1600], 16).unwrap();
    assert_eq!(
        d.lookup(&r, &input[..1615], 16, 0.6, ["a"].into_iter())
            .unwrap()
            .units,
        960
    );
}

#[test]
fn placement_multiple_holders_and_deepest_eligible_verified_tip() {
    let d = Directory::new();
    let mut tokens = vec![5; 4080];
    d.record(&probe(&tokens[..2800]), "a", None);
    d.record(&probe(&tokens[..3888]), "c", None);
    let wire = bincode::serialize(&pack(&probe(&tokens[..3888]), "b")).unwrap();
    assert!(d.receive(&wire).is_some());
    let h = get(&d, &tokens).unwrap();
    assert_eq!(h.units, 3888);
    assert_eq!(h.holders, [TenantId::from("b"), TenantId::from("c")]);
    assert_eq!(h.origin(Some("b")), Some("peer"));
    assert_eq!(h.origin(Some("c")), Some("local"));
    assert_eq!(h.origin(Some("a")), None);
    assert_eq!(h.origin(None), None);
    let h = d
        .lookup(&probe(&tokens), &tokens, 0, 0.6, ["a"].into_iter())
        .unwrap();
    assert_eq!(h.units, 2800);
    tokens[3001] += 1;
    assert_eq!(get(&d, &tokens).unwrap().units, 2800);
    tokens[2799] += 1;
    assert!(get(&d, &tokens).is_none());
}

#[test]
fn placement_removal_during_lookup_keeps_the_deepest_live_eligible_holders() {
    let d = Directory::new();
    let tokens = [7; 512];
    let p = probe(&tokens);
    d.record(&probe(&tokens[..384]), "c", None);
    d.record(&p, "a", None);
    d.record(&p, "ineligible", None);
    let wire = bincode::serialize(&pack(&p, "b")).unwrap();
    assert!(d.receive(&wire).is_some());

    let lookup = |removed| {
        let eligible = ["c", "a", "b", "b", "d"].into_iter().inspect(|&url| {
            if url == "d" {
                d.forget(None, removed);
            }
        });
        d.lookup(&p, &tokens, 0, 0.6, eligible).unwrap()
    };
    let both = lookup("ineligible");
    assert_eq!(both.holders, [TenantId::from("a"), TenantId::from("b")]);

    let peer = lookup("a");
    assert_eq!(peer.units, 512);
    assert_eq!(peer.holders, [TenantId::from("b")]);
    assert_eq!(peer.origin(Some("b")), Some("peer"));

    let shorter = lookup("b");
    assert_eq!(shorter.units, 384);
    assert_eq!(shorter.holders, [TenantId::from("c")]);
    assert_eq!(shorter.origin(Some("c")), Some("local"));
}

#[test]
fn placement_many_bands_keep_the_deepest_record_per_eligible_worker() {
    let d = Directory::new();
    let tokens = [7; 2048];
    let p = probe(&tokens);
    for len in [512, 1024, 2048] {
        let tip = probe(&tokens[..len]);
        for url in ["a", "b", "c", "d", "e", "f", "g"] {
            d.record(&tip, url, None);
        }
    }
    let eligible = ["c", "a", "c", "b"].into_iter();
    let hit = d.lookup(&p, &tokens, 0, 0.1, eligible).unwrap();
    assert_eq!(hit.units, 2048);
    assert_eq!(hit.holders, ["c", "a", "b"].map(TenantId::from));
    let shorter = probe(&tokens[..1024]);
    d.record(&shorter, "h", None);
    let hit = d.lookup(&p, &tokens, 0, 0.1, ["h"].into_iter()).unwrap();
    assert_eq!(hit.units, 1024);
    assert_eq!(hit.origin(Some("h")), Some("local"));
}

#[test]
fn placement_expiry_duplicate_and_removal_do_not_resurrect() {
    let d = Directory::new();
    let tokens = vec![1; 2048];
    let p = probe(&tokens);
    let msg = pack(&p, "a");
    let wire = bincode::serialize(&msg).unwrap();
    assert!(d.store(msg, Some(msg.sent_ms), Instant::now() - TTL));
    assert!(d.receive(&wire).is_none());
    assert!(get(&d, &tokens).is_none());
    d.record(&p, "a", None);
    assert!(get(&d, &tokens).is_some());
    d.forget(Some("m2"), "a");
    assert!(get(&d, &tokens).is_some());
    d.forget(Some("m"), "a");
    assert!(get(&d, &tokens).is_none());
    assert!(d.receive(&wire).is_none());
    d.record(&p, "b", None);
    assert!(get(&d, &tokens).is_some());
    d.forget(None, "b");
    assert!(get(&d, &tokens).is_none());
}

#[test]
fn placement_fast_peer_cannot_bypass_the_removal_window() {
    let tokens = [7; 512];
    let p = probe(&tokens);
    for model in [None, Some("m")] {
        let d = Directory::new();
        let mut msg = pack(&p, "a");
        d.forget(model, "a");
        let removed = d
            .barrier(model.map(|_| p.tip.scope.model), msg.worker)
            .load(Ordering::Acquire);
        let cutoff = removed + MAX_TRANSIT_MS;
        msg.sent_ms = cutoff + 1_000;
        let now = Instant::now();
        assert!(!d.store(msg, Some(removed + 2_000), now));
        assert!(!d.store(msg, Some(cutoff), now));
        assert!(get(&d, &tokens).is_none());
        assert!(d.store(msg, Some(cutoff + 1), now));
        assert!(!d.store(msg, Some(cutoff + 2), now));
        assert_eq!(get(&d, &tokens).unwrap().origin(Some("a")), Some("peer"));
        msg.sent_ms = removed + 1;
        assert!(d.store(msg, None, now));
        assert_eq!(get(&d, &tokens).unwrap().origin(Some("a")), Some("local"));
    }
}

#[test]
fn placement_bounded_under_shared_head_churn_and_reads_never_promote() {
    let d = Directory::new();
    assert_eq!(d.rows.len() * WAYS, 16_384);
    let bytes = size_of_val(&*d.rows) + size_of_val(&*d.removed);
    assert!(bytes <= 2 * 1024 * 1024, "{bytes}");
    let mut tokens = vec![1; 2032];
    let now = Instant::now();
    for i in 0..=WAYS {
        tokens[1024] = i as u32;
        assert!(d.store(
            pack(&probe(&tokens), "b"),
            None,
            now - Duration::from_secs((WAYS - i) as u64)
        ));
        if i == WAYS - 1 {
            tokens[1024] = 0;
            assert!(get(&d, &tokens).is_some());
        }
    }
    for i in 0..=WAYS {
        tokens[1024] = i as u32;
        assert_eq!(get(&d, &tokens).is_some(), i != 0);
    }
    tokens[1024] = 123456;
    assert!(get(&d, &tokens).is_none());
}

#[test]
fn placement_hot_record_is_coalesced_and_busy_bucket_is_best_effort() {
    let d = Directory::new();
    let tokens = vec![7; 4096];
    let p = probe(&tokens);
    let now = Instant::now();
    let wire = pack(&p, "a");
    assert!(d.store(wire, None, now));
    for i in 1..100 {
        assert!(!d.store(wire, None, now + Duration::from_millis(i * 10)));
    }
    assert!(d.store(wire, None, now + REPUBLISH));
    let _guard = d.rows[p.tip.band as usize % ROWS].lock();
    assert!(!d.store(wire, None, now));
    assert!(get(&d, &tokens).is_none());
}

#[test]
fn placement_dispatch_skips_a_removal_in_progress() {
    let d = Directory::new();
    let tokens = [7; 512];
    let p = probe(&tokens);
    {
        let _removing = d.publication.write();
        d.record(&p, "a", None);
    }
    assert!(get(&d, &tokens).is_none());
    d.record(&p, "a", None);
    assert!(get(&d, &tokens).is_some());
}

#[test]
fn placement_lookup_skips_a_remote_removal_in_progress() {
    let d = Directory::new();
    let tokens = [7; 512];
    let p = probe(&tokens);
    d.record(&p, "a", None);
    assert!(get(&d, &tokens).is_some());
    let removed = d.remove_and_forget(|| {
        assert!(get(&d, &tokens).is_none());
        None
    });
    assert!(removed.is_none());
    assert!(get(&d, &tokens).is_some(), "failed removal keeps the hint");

    let stale = ["a"].into_iter().inspect(|url| d.forget(None, url));
    assert!(d.lookup(&p, &tokens, 0, 0.6, stale).is_none());
}
