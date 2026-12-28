use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Barrier, Mutex,
    },
    thread,
};

use super::super::{
    intern_tenant, restored_epoch_bound, SnapshotNode, Tree, TreeSnapshot, EPOCH_COUNTER,
    MAX_CLOCK_CEILING, MAX_RESTORED_EPOCH_AHEAD, NODE_WEIGHT,
};

static CLOCK_LOCK: Mutex<()> = Mutex::new(());

fn snap_node(edge: &str, tenants: &[(&str, u64)], child_count: u32) -> SnapshotNode {
    SnapshotNode {
        edge: edge.to_string(),
        tenants: tenants
            .iter()
            .map(|(tenant, epoch)| ((*tenant).to_string(), *epoch))
            .collect(),
        child_count,
    }
}

fn leaf_timestamp(tree: &Tree, path: &str, tenant: &str) -> Option<u64> {
    tree.iter_entries()
        .find(|(entry_path, _)| entry_path == path)
        .and_then(|(_, tenants)| {
            tenants
                .into_iter()
                .find(|(id, _)| id.as_ref() == tenant)
                .map(|(_, ts)| ts)
        })
}

fn sample_hit_leaf(tree: &Tree, path: &str, tenant: &str) {
    let before = leaf_timestamp(tree, path, tenant).expect("live leaf");
    for _ in 0..10_000 {
        let matched = tree.match_prefix_with_counts(path);
        assert_eq!(matched.matched_char_count, path.len());
        if leaf_timestamp(tree, path, tenant) != Some(before) {
            return;
        }
    }
    panic!("sampled hit never stamped {path}");
}

fn mix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn sampled_hit_on_one_restored_leaf_does_not_evict_it_before_untouched_peer() {
    let _guard = CLOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let one_leaf = 5 + NODE_WEIGHT;

    for mode in 0..3 {
        let cur = EPOCH_COUNTER.load(Ordering::Relaxed);
        let bound = restored_epoch_bound();
        for (a_epoch, b_epoch) in [
            (cur + 100, cur + 99),
            (cur + 99, cur + 100),
            (bound, bound - 1),
            (bound + 1, bound),
            (u64::MAX, u64::MAX - 1),
            (u64::MAX - 1, u64::MAX),
        ] {
            let snap = TreeSnapshot {
                nodes: vec![
                    snap_node("", &[("t1", 1)], 2),
                    snap_node("alpha", &[("t1", a_epoch)], 0),
                    snap_node("bravo", &[("t1", b_epoch)], 0),
                ],
            };
            let tree = match mode {
                0 => Tree::from_snapshot(&snap),
                1 => {
                    let local = Tree::new();
                    local.merge_snapshot(&snap);
                    local
                }
                _ => {
                    let local = Tree::new();
                    let remote = Tree::new();
                    remote.insert_text("alpha", "t1");
                    remote.insert_text("bravo", "t1");
                    let ra = Arc::clone(remote.root.children.get(&'a').expect("a").value());
                    let rb = Arc::clone(remote.root.children.get(&'b').expect("b").value());
                    ra.tenant_last_access_time
                        .insert(intern_tenant("t1"), a_epoch);
                    rb.tenant_last_access_time
                        .insert(intern_tenant("t1"), b_epoch);
                    local.merge_tree(&remote);
                    local
                }
            };
            sample_hit_leaf(&tree, "alpha", "t1");
            tree.evict_tenant_by_size(one_leaf);
            assert_eq!(
                tree.prefix_match_tenant("alpha", "t1"),
                "alpha",
                "mode {mode}: hit leaf alpha evicted for ({a_epoch}, {b_epoch})"
            );
            assert_eq!(
                tree.prefix_match_tenant("bravo", "t1"),
                "",
                "mode {mode}: untouched bravo survived for ({a_epoch}, {b_epoch})"
            );
        }
    }
}

#[test]
fn concurrent_live_merge_tree_keeps_hottest_leaf_over_200_trials() {
    let remote = Arc::new(Tree::new());
    remote.insert_text("z-old", "t1");
    for i in 0..256u32 {
        remote.insert_text(&format!("m-mid-{i:03}"), "t1");
    }
    remote.insert_text("a-hot", "t1");

    let stop = Arc::new(AtomicBool::new(false));
    let ready = Arc::new(Barrier::new(2));
    let reader_remote = Arc::clone(&remote);
    let reader_stop = Arc::clone(&stop);
    let reader_ready = Arc::clone(&ready);

    let reader = thread::spawn(move || {
        reader_ready.wait();
        while !reader_stop.load(Ordering::Acquire) {
            assert_eq!(reader_remote.prefix_match_tenant("a-hot", "t1"), "a-hot");
        }
    });

    ready.wait();
    for trial in 0..200 {
        let local = Tree::new();
        local.merge_tree(&remote);
        let total = local.total_char_size();
        local.evict_tenant_by_size(total - 1);
        assert!(
            local.root.children.contains_key(&'a'),
            "trial {trial}: hottest live leaf a-hot was evicted"
        );
        assert!(
            !local.root.children.contains_key(&'z'),
            "trial {trial}: oldest live leaf z-old survived over a-hot"
        );
    }

    stop.store(true, Ordering::Release);
    reader.join().expect("reader panicked");
}

#[test]
fn repeated_merge_snapshot_with_oversized_epoch_keeps_locally_hit_leaf() {
    let _guard = CLOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let one_leaf = 5 + NODE_WEIGHT;
    let initial = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 2),
            snap_node("alpha", &[("t1", u64::MAX - 1)], 0),
            snap_node("bravo", &[("t1", u64::MAX)], 0),
        ],
    };
    let repeated = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 1),
            snap_node("alpha", &[("t1", u64::MAX - 1)], 0),
        ],
    };

    // Case A1: restore, hit alpha, re-merge alpha with oversized epoch, evict -> alpha survives.
    let tree_a1 = Tree::from_snapshot(&initial);
    sample_hit_leaf(&tree_a1, "alpha", "t1");
    tree_a1.merge_snapshot(&repeated);
    tree_a1.evict_tenant_by_size(one_leaf);
    assert_eq!(tree_a1.prefix_match_tenant("alpha", "t1"), "alpha");
    assert_eq!(tree_a1.prefix_match_tenant("bravo", "t1"), "");

    // Case A2: restore, hit bravo then alpha, re-merge alpha with oversized epoch -> alpha survives.
    let tree_a2 = Tree::from_snapshot(&initial);
    assert_eq!(tree_a2.prefix_match_tenant("bravo", "t1"), "bravo");
    assert_eq!(tree_a2.prefix_match_tenant("alpha", "t1"), "alpha");
    tree_a2.merge_snapshot(&repeated);
    tree_a2.evict_tenant_by_size(one_leaf);
    assert_eq!(tree_a2.prefix_match_tenant("alpha", "t1"), "alpha");
    assert_eq!(tree_a2.prefix_match_tenant("bravo", "t1"), "");
}

#[test]
fn restored_epoch_bound_clamps_hostile_epochs_and_skips_root_clock_advance() {
    let _guard = CLOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let before = EPOCH_COUNTER.load(Ordering::Relaxed);
    let bound = restored_epoch_bound();
    assert!(
        bound
            >= before
                .saturating_add(MAX_RESTORED_EPOCH_AHEAD)
                .min(MAX_CLOCK_CEILING)
    );
    assert!(bound <= MAX_CLOCK_CEILING);
    const {
        assert!(u64::MAX - MAX_CLOCK_CEILING >= (1 << 48));
    }

    // Extreme root epoch in from_snapshot and merge_tree is clamped and never advances the clock.
    let root_only_snap = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", u64::MAX)], 1),
            snap_node("alpha", &[("t1", 10)], 0),
        ],
    };
    let restored = Tree::from_snapshot(&root_only_snap);
    let after_restore = EPOCH_COUNTER.load(Ordering::Relaxed);
    assert!(
        after_restore < before + 1_000_000,
        "root epoch must not advance EPOCH_COUNTER in from_snapshot"
    );
    let root_ts = restored
        .root
        .tenant_last_access_time
        .get("t1")
        .expect("root ts");
    assert!(root_ts <= MAX_CLOCK_CEILING);

    let remote_root_high = Tree::new();
    remote_root_high.insert_text("alpha", "t1");
    remote_root_high
        .root
        .tenant_last_access_time
        .insert(intern_tenant("t1"), u64::MAX);
    let before_merge = EPOCH_COUNTER.load(Ordering::Relaxed);
    let local = Tree::new();
    local.merge_tree(&remote_root_high);
    assert!(
        EPOCH_COUNTER.load(Ordering::Relaxed) < before_merge + 1_000_000,
        "root epoch must not advance EPOCH_COUNTER in merge_tree"
    );
    assert!(
        local.root.tenant_last_access_time.get("t1").expect("root") <= MAX_CLOCK_CEILING,
        "root epoch must be clamped in merge_tree"
    );

    // Exact bound vs bound + 1 round-trip pinning.
    let now = EPOCH_COUNTER.load(Ordering::Relaxed);
    let at_bound = now
        .saturating_add(MAX_RESTORED_EPOCH_AHEAD)
        .min(MAX_CLOCK_CEILING);
    let boundary_snap = TreeSnapshot {
        nodes: vec![
            snap_node("", &[("t1", 1)], 2),
            snap_node("alpha", &[("t1", at_bound)], 0),
            snap_node("bravo", &[("t1", at_bound.saturating_add(1))], 0),
        ],
    };
    let boundary_tree = Tree::from_snapshot(&boundary_snap);
    let alpha_ts = leaf_timestamp(&boundary_tree, "alpha", "t1").expect("alpha");
    let bravo_ts = leaf_timestamp(&boundary_tree, "bravo", "t1").expect("bravo");
    assert_eq!(alpha_ts, at_bound, "epoch at bound must not be clamped");
    assert!(
        bravo_ts <= alpha_ts + 1_000 && bravo_ts <= MAX_CLOCK_CEILING,
        "epoch beyond bound must clamp to bound"
    );
    assert!(
        EPOCH_COUNTER.load(Ordering::Relaxed) > alpha_ts,
        "clock must advance strictly past max restored leaf epoch"
    );
}

#[test]
fn eviction_order_matches_plain_model_across_200k_steps() {
    let _guard = CLOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let leaf_names: Vec<String> = (0..10)
        .map(|idx| format!("{}-leaf", (b'a' + idx as u8) as char))
        .collect();
    let one_leaf = 6 + NODE_WEIGHT;
    let mut total_steps = 0usize;

    // 100 fixed seeds x ~2,000 steps each = >200,000 model-checked steps.
    for seed in 0..100u64 {
        let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
        let bound = restored_epoch_bound();
        let cur = EPOCH_COUNTER.load(Ordering::Relaxed);
        let mut nodes = vec![snap_node("", &[("t1", 1)], leaf_names.len() as u32)];
        let mut model: BTreeMap<String, u64> = BTreeMap::new();
        for (idx, name) in leaf_names.iter().enumerate() {
            let raw = match (seed + idx as u64) % 5 {
                0 => cur + 500 + (idx as u64) * 17,
                1 => bound,
                2 => bound.saturating_add(1),
                3 => u64::MAX,
                _ => (idx as u64) * 11 + 1,
            };
            nodes.push(snap_node(name, &[("t1", raw)], 0));
        }
        let snap = TreeSnapshot { nodes };
        let tree = match seed % 3 {
            0 => Tree::from_snapshot(&snap),
            1 => {
                let local = Tree::new();
                local.merge_snapshot(&snap);
                local
            }
            _ => {
                let local = Tree::new();
                let remote = Tree::from_snapshot(&snap);
                local.merge_tree(&remote);
                local
            }
        };
        for name in &leaf_names {
            let ts = leaf_timestamp(&tree, name, "t1").expect("restored leaf");
            assert!(ts <= MAX_CLOCK_CEILING);
            model.insert(name.clone(), ts);
        }

        // Run ~2,000 steps per seed of sampled hits, direct hits, merges, splits, and evictions.
        for step in 0..2_000usize {
            total_steps += 1;
            let op = mix64(&mut rng) % 100;
            if op < 72 {
                // Sampled hit on a live leaf.
                let pick = (mix64(&mut rng) as usize) % model.len();
                let target = model.keys().nth(pick).expect("live key").clone();
                let res = tree.match_prefix_with_counts(&target);
                assert_eq!(res.matched_char_count, target.len());
                if let Some(now_ts) = leaf_timestamp(&tree, &target, "t1") {
                    let prev_ts = model[&target];
                    if now_ts != prev_ts {
                        assert!(
                            now_ts > prev_ts,
                            "seed {seed} step {step}: sampled hit lowered {target} from {prev_ts} to {now_ts}"
                        );
                        model.insert(target, now_ts);
                    }
                }
            } else if op < 85 {
                // Direct hit (`prefix_match_tenant`).
                let pick = (mix64(&mut rng) as usize) % model.len();
                let target = model.keys().nth(pick).expect("live key").clone();
                assert_eq!(tree.prefix_match_tenant(&target, "t1"), target);
                let now_ts = leaf_timestamp(&tree, &target, "t1").expect("live");
                assert!(now_ts > model[&target]);
                model.insert(target, now_ts);
            } else if op < 92 {
                // Merge a fresh snapshot with extreme/ordinary epoch for a live leaf.
                let pick = (mix64(&mut rng) as usize) % model.len();
                let target = model.keys().nth(pick).expect("live key").clone();
                let raw = match step % 3 {
                    0 => EPOCH_COUNTER.load(Ordering::Relaxed) + 50,
                    1 => u64::MAX,
                    _ => 5,
                };
                let delta = TreeSnapshot {
                    nodes: vec![
                        snap_node("", &[("t1", 1)], 1),
                        snap_node(&target, &[("t1", raw)], 0),
                    ],
                };
                tree.merge_snapshot(&delta);
                let now_ts = leaf_timestamp(&tree, &target, "t1").expect("live");
                assert!(now_ts >= model[&target]);
                model.insert(target, now_ts);
            } else if op < 95 && model.len() < leaf_names.len() {
                // Re-insert an evicted leaf.
                if let Some(missing) = leaf_names.iter().find(|n| !model.contains_key(*n)) {
                    tree.insert_text(missing, "t1");
                    let ts = leaf_timestamp(&tree, missing, "t1").expect("inserted");
                    model.insert(missing.clone(), ts);
                }
            } else if op < 97 {
                // Exercise a split on a snapshot of the current tree with another tenant and
                // verify the split prefix and suffix keep exact model timestamps and LRU order.
                let pick = (mix64(&mut rng) as usize) % model.len();
                let target = model.keys().nth(pick).expect("live key").clone();
                let split_tree = Tree::from_snapshot(&tree.snapshot());
                let side = format!("{}-side", &target[..1]);
                let prefix = format!("{}-", &target[..1]);
                let before_ts = model[&target];
                split_tree.insert_text(&side, "t2");
                assert_eq!(leaf_timestamp(&split_tree, &target, "t1"), Some(before_ts));
                assert_eq!(leaf_timestamp(&split_tree, &prefix, "t1"), Some(before_ts));
                split_tree.evict_by_tenant(
                    &Arc::from("t1"),
                    split_tree.get_used_size_per_tenant()["t1"] - 1,
                );
                let min_ts = *model.values().min().expect("non-empty");
                let gone: Vec<String> = model
                    .keys()
                    .filter(|k| leaf_timestamp(&split_tree, k, "t1").is_none())
                    .cloned()
                    .collect();
                if let Some(evicted_leaf) = gone.first() {
                    assert_eq!(model[evicted_leaf], min_ts);
                }
            } else if model.len() > 2 {
                // Evict one leaf and verify exact agreement with the plain timestamp model.
                let min_ts = *model.values().min().expect("non-empty");
                let tied_victims: Vec<String> = model
                    .iter()
                    .filter(|(_, &ts)| ts == min_ts)
                    .map(|(k, _)| k.clone())
                    .collect();
                let target_size = (model.len() - 1) * one_leaf;
                if step.is_multiple_of(2) {
                    tree.evict_tenant_by_size(target_size);
                } else {
                    tree.evict_by_tenant(&Arc::from("t1"), target_size);
                }
                let evicted: Vec<String> = model
                    .keys()
                    .filter(|k| leaf_timestamp(&tree, k, "t1").is_none())
                    .cloned()
                    .collect();
                assert_eq!(
                    evicted.len(),
                    1,
                    "seed {seed} step {step}: evicted {evicted:?}"
                );
                assert!(
                    tied_victims.contains(&evicted[0]),
                    "seed {seed} step {step}: evicted {} (ts={}) instead of min {tied_victims:?} (ts={min_ts})",
                    evicted[0],
                    model[&evicted[0]]
                );
                model.remove(&evicted[0]);
            }
        }
    }
    assert!(total_steps >= 200_000);
}
