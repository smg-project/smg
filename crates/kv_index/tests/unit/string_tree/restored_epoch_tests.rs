use std::{
    collections::BTreeMap,
    env,
    process::Command,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
};

use super::{
    super::{
        credible_epoch, intern_tenant, moved_clock, SnapshotNode, Tree, TreeSnapshot,
        EPOCH_COUNTER, MATCH_SAMPLE_PERIOD, MAX_CREDIBLE_EPOCH, NODE_WEIGHT,
    },
    wait_until, ClearExtendHookOnDrop, SetFlagOnDrop, AFTER_CLONE_GRAFT_HOOK, RESTORE_REREADS,
};

fn clock() -> u64 {
    EPOCH_COUNTER.load(Ordering::Relaxed)
}

/// A snapshot of `t1` holding each `(leaf, epoch)` under the root.
fn snap(leaves: &[(&str, u64)]) -> TreeSnapshot {
    let node = |edge: &str, epoch, child_count| SnapshotNode {
        edge: edge.to_string(),
        tenants: vec![("t1".to_string(), epoch)],
        child_count,
    };
    let mut nodes = vec![node("", 1, leaves.len() as u32)];
    nodes.extend(leaves.iter().map(|&(leaf, epoch)| node(leaf, epoch, 0)));
    TreeSnapshot { nodes }
}

/// `snap` through one of the three imports, and through no other: each restore moves the clock.
fn import(snap: &TreeSnapshot, way: u64) -> Tree {
    let local = Tree::new();
    match way % 3 {
        0 => return Tree::from_snapshot(snap),
        1 => local.merge_snapshot(snap),
        _ => local.merge_tree(&Tree::from_snapshot(snap)),
    }
    local
}

fn leaf_timestamp(tree: &Tree, path: &str) -> Option<u64> {
    let (_, tenants) = tree.iter_entries().find(|(entry, _)| entry == path)?;
    let (_, stamp) = tenants.into_iter().find(|(id, _)| id.as_ref() == "t1")?;
    Some(stamp)
}

fn sampled_hit(tree: &Tree, path: &str) {
    let before = leaf_timestamp(tree, path).expect("live leaf");
    for _ in 0..10_000 {
        let matched = tree.match_prefix_with_counts(path);
        assert_eq!(matched.matched_char_count, path.len());
        if leaf_timestamp(tree, path) != Some(before) {
            return;
        }
    }
    panic!("sampled hit never stamped {path}");
}

fn assert_bravo_evicted_first(tree: &Tree, case: &str) {
    tree.evict_tenant_by_size(5 + NODE_WEIGHT);
    assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "alpha", "{case}");
    assert_eq!(tree.prefix_match_tenant("bravo", "t1"), "", "{case}");
}

fn mix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[test]
fn an_epoch_is_credible_up_to_the_limit_or_below_the_local_clock() {
    let limit = MAX_CREDIBLE_EPOCH;
    let cases = [
        (0, 0, 0),
        (limit, 0, limit),
        (limit + 1, 0, 0),
        (limit + 1, limit + 1, 0),
        (limit + 1, limit + 2, limit + 1),
        (u64::MAX, limit + 2, 0),
    ];
    for (epoch, clock, restored) in cases {
        assert_eq!(credible_epoch(epoch, clock), restored, "{epoch} at {clock}");
    }
}

#[test]
fn a_restore_writes_only_a_clock_that_is_behind_it() {
    for clock in 0..40 {
        for floor in 0..40 {
            let mut reached = clock;
            while reached < floor {
                reached += MATCH_SAMPLE_PERIOD;
            }
            let expected = (reached != clock).then_some(reached);
            assert_eq!(moved_clock(clock, floor), expected, "{clock} to {floor}");
        }
    }
}

#[test]
fn a_restore_reads_the_tree_again_only_if_the_newest_entry_was_replaced() {
    let twice = |first, second| {
        let mut listed = snap(&[("a", first), ("b", 50)]);
        listed.nodes[1].tenants.push(("t1".to_string(), second));
        listed
    };
    let cases = [
        ("nothing listed", Tree::new().snapshot(), 0),
        ("nothing replaced", snap(&[("a", 60), ("b", 50)]), 0),
        ("a tenant listed twice, newest last", twice(9, 60), 0),
        ("an older entry lost", twice(9, 3), 0),
        ("the newest entry lost", twice(60, 3), 1),
        (
            "the newest so far lost",
            snap(&[("ab", 9), ("ac", 3), ("b", 50)]),
            0,
        ),
        (
            "the newest leaf lost",
            snap(&[("ab", 60), ("ac", 3), ("b", 50)]),
            1,
        ),
        (
            "an older leaf lost",
            snap(&[("b", 50), ("ab", 9), ("ac", 3)]),
            0,
        ),
    ];
    for (case, listed, rereads) in cases {
        RESTORE_REREADS.set(0);
        Tree::from_snapshot(&listed);
        assert_eq!(RESTORE_REREADS.get(), rereads, "{case}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "Miri starts no process")]
fn a_restore_that_keeps_no_epoch_leaves_a_fresh_clock_alone() {
    // Only at 0 can a clock show that it moved for nothing, so each case has a process of its own.
    const CASE: &str = "KV_INDEX_FRESH_CLOCK_CASE";
    let mut replaced = snap(&[("ab", 3), ("ac", 0)]);
    replaced.nodes[0].tenants.clear();
    replaced.nodes[2].tenants.clear();
    let cases = [
        ("an empty tree", Tree::new().snapshot()),
        ("its only tenant replaced", replaced),
    ];
    let Some(name) = env::var_os(CASE) else {
        let (_, module) = module_path!().split_once("::").expect("a module");
        let test = format!("{module}::a_restore_that_keeps_no_epoch_leaves_a_fresh_clock_alone");
        for (name, _) in cases {
            let mut child = Command::new(env::current_exe().expect("this test binary"));
            let child = child.args(["--exact", &test]).env(CASE, name);
            let output = child.output().expect("the child run");
            let printed = String::from_utf8_lossy(&output.stdout);
            let passed = output.status.success() && printed.contains("1 passed");
            assert!(passed, "{name}: {printed}");
        }
        return;
    };
    let (_, nothing) = cases.iter().find(|case| *case.0 == *name).expect("a case");
    assert_eq!(clock(), 0, "not a fresh process");
    assert_eq!(Tree::from_snapshot(nothing).total_char_size(), 0);

    let tree = Tree::new();
    tree.insert_text("a", "t1");
    tree.merge_snapshot(&snap(&[("b", 4)]));
    tree.evict_tenant_by_size(tree.total_char_size() - 1);
    assert_eq!(
        leaf_timestamp(&tree, "a"),
        None,
        "a, drawn first, outlived b"
    );
    assert_eq!(leaf_timestamp(&tree, "b"), Some(4));
}

#[test]
fn a_hit_on_a_restored_leaf_outlasts_its_untouched_peer() {
    for way in 0..3 {
        let far = clock() + (1 << 40);
        for (alpha, bravo) in [
            (far, far - 1),
            (far - 1, far),
            (MAX_CREDIBLE_EPOCH + 1, far),
            (u64::MAX, u64::MAX - 1),
            (u64::MAX - 1, u64::MAX),
        ] {
            let case = format!("way {way}, alpha {alpha}, bravo {bravo}");
            let tree = import(&snap(&[("alpha", alpha), ("bravo", bravo)]), way);
            sampled_hit(&tree, "alpha");
            assert_bravo_evicted_first(&tree, &case);
        }
    }
}

#[test]
fn a_replayed_older_epoch_never_lifts_an_untouched_leaf_over_a_hit() {
    let far = clock() + (1 << 40);
    for bravo in [far, MAX_CREDIBLE_EPOCH + 9, u64::MAX - 1] {
        let tree = Tree::from_snapshot(&snap(&[("alpha", bravo + 1), ("bravo", bravo)]));
        assert_eq!(tree.prefix_match_tenant("alpha", "t1"), "alpha");
        for older in 1..4 {
            tree.merge_snapshot(&snap(&[("bravo", bravo - older)]));
        }
        assert_bravo_evicted_first(&tree, &format!("bravo {bravo}"));
    }
}

#[test]
fn a_merge_moves_the_clock_before_another_thread_sees_its_leaves() {
    let tree = Arc::new(Tree::new());
    tree.insert_text("p-hot", "t1");
    tree.insert_text("p-other", "t1");
    let far = clock() + (1 << 50);
    let mut peer = snap(&[("p-", 1), ("cold", far), ("last", far)]);
    peer.nodes[0].child_count = 1;
    peer.nodes[1].child_count = 2;

    let _clear = ClearExtendHookOnDrop;
    let (shared, mut clones) = (Arc::clone(&tree), 0);
    AFTER_CLONE_GRAFT_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            clones += 1;
            // At the clone of `last`, `cold` is in the tree and the merge holds no lock.
            if clones == 2 {
                let tree = Arc::clone(&shared);
                let other = thread::spawn(move || {
                    assert_eq!(leaf_timestamp(&tree, "p-cold"), Some(far));
                    assert_eq!(tree.prefix_match_tenant("p-hot", "t1"), "p-hot");
                });
                other.join().expect("other thread panicked");
            }
        }));
    });
    tree.merge_snapshot(&peer);

    let hot = leaf_timestamp(&tree, "p-hot").expect("p-hot");
    assert!(
        hot > far,
        "a hit made beside the imported leaf drew {hot}, behind its epoch {far}"
    );
}

#[test]
fn a_live_merge_compares_epochs_past_the_limit_by_age() {
    let live = |leaves: &[(&str, u64)]| {
        let tree = Tree::new();
        for (leaf, epoch) in leaves {
            tree.insert_text(leaf, "t1");
            let node = tree.root.children.get(&leaf.chars().next().expect("first"));
            node.expect("leaf")
                .tenant_last_access_time
                .insert(intern_tenant("t1"), *epoch);
        }
        tree
    };
    for limit in [MAX_CREDIBLE_EPOCH, u64::MAX - 3] {
        let local = live(&[("alpha", limit + 1), ("bravo", limit + 2)]);
        local.merge_tree(&live(&[("alpha", limit + 3)]));
        assert_eq!(leaf_timestamp(&local, "alpha"), Some(limit + 3));
        assert_bravo_evicted_first(&local, &format!("limit {limit}"));
    }
}

#[test]
fn a_live_merge_keeps_the_leaf_that_another_thread_is_hitting() {
    let remote = Arc::new(Tree::new());
    // The oldest leaf but for the hits of the other thread.
    remote.insert_text("a-hot", "t1");
    remote.insert_text("z-old", "t1");
    for i in 0..256u32 {
        remote.insert_text(&format!("m-mid-{i:03}"), "t1");
    }

    let hot = |tree: &Tree| {
        let node = tree.root.children.get(&'a').expect("a-hot");
        node.tenant_last_access_time.get("t1").expect("a-hot")
    };
    let stop = Arc::new(AtomicBool::new(false));
    let _clear = ClearExtendHookOnDrop;
    thread::scope(|scope| {
        // Set on a panic too: the scope joins the other thread before it passes the panic on.
        let _stop = SetFlagOnDrop(Arc::clone(&stop));
        scope.spawn(|| {
            while !stop.load(Ordering::Acquire) {
                assert_eq!(remote.prefix_match_tenant("a-hot", "t1"), "a-hot");
            }
        });
        for round in 0..200 {
            let before = hot(&remote);
            assert!(wait_until(|| hot(&remote) > before), "{round}: no hit");
            let hit = hot(&remote);
            let local = Tree::new();
            // A node of both trees: the hook runs for what the merge clones below one.
            local.insert_text("m-mid-", "t1");
            let beside = Arc::new(AtomicBool::new(false));
            let (merging, landed) = (Arc::clone(&remote), Arc::clone(&beside));
            let hook = move || landed.store(wait_until(|| hot(&merging) > hit), Ordering::Relaxed);
            AFTER_CLONE_GRAFT_HOOK.with(|cell| *cell.borrow_mut() = Some(Box::new(hook)));
            local.merge_tree(&remote);
            assert!(beside.load(Ordering::Relaxed), "{round}: no hit beside it");
            assert!(hot(&local) >= hit, "{round}: the merge lost a hit");
            local.evict_tenant_by_size(local.total_char_size() - 1);
            let has = |key| local.root.children.contains_key(&key);
            assert_eq!((has('a'), has('z')), (true, false), "{round}");
        }
    });
}

#[test]
fn eviction_order_matches_a_plain_model() {
    type Model = BTreeMap<String, u64>;
    let live = |tree: &Tree| -> Model {
        let leaves = tree.iter_entries().filter(|(path, _)| !path.is_empty());
        leaves.map(|(path, tenants)| (path, tenants[0].1)).collect()
    };
    let restored = |epoch| if epoch > MAX_CREDIBLE_EPOCH { 0 } else { epoch };
    let names: Vec<String> = ('a'..='j').map(|c| format!("{c}-leaf")).collect();

    for seed in 0..100u64 {
        let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
        let now = clock();
        let leaves: Vec<(&str, u64)> = (0u64..)
            .zip(&names)
            .map(|(idx, name)| {
                let epoch = match (seed + idx) % 5 {
                    0 => now + 500 + idx * 17,
                    1 => now + (1 << 40),
                    2 => MAX_CREDIBLE_EPOCH + 1 + idx,
                    3 => u64::MAX,
                    _ => idx * 11 + 1,
                };
                (name.as_str(), epoch)
            })
            .collect();
        let tree = import(&snap(&leaves), seed);
        let mut model: Model = leaves
            .iter()
            .map(|&(name, epoch)| (name.to_string(), restored(epoch)))
            .collect();
        assert_eq!(live(&tree), model, "seed {seed}");

        for step in 0..2_000u64 {
            let case = format!("seed {seed} step {step}");
            let op = mix64(&mut rng) % 100;
            let pick = mix64(&mut rng) as usize % model.len();
            let target = model.keys().nth(pick).expect("live key").clone();
            let known = model[&target];
            let newest = *model.values().max().expect("non-empty");
            if op < 85 {
                let sampled = op < 72;
                if sampled {
                    let _ = tree.match_prefix_with_counts(&target);
                } else {
                    assert_eq!(tree.prefix_match_tenant(&target, "t1"), target);
                }
                let stamp = live(&tree)[&target];
                assert!(
                    stamp > newest || (sampled && stamp == known),
                    "{case}: hit on {target} moved {known} to {stamp}, newest {newest}"
                );
                model.insert(target, stamp);
            } else if op < 92 {
                let epoch = [clock() + 50, u64::MAX, 5][step as usize % 3];
                tree.merge_snapshot(&snap(&[(&target, epoch)]));
                model.insert(target, known.max(restored(epoch)));
            } else if op < 95 {
                if let Some(gone) = names.iter().find(|name| !model.contains_key(*name)) {
                    tree.insert_text(gone, "t1");
                    let stamp = live(&tree)[gone];
                    assert!(stamp > newest, "{case}");
                    model.insert(gone.clone(), stamp);
                }
            } else if op < 97 {
                // A split copies the stamp to both halves.
                let split = Tree::from_snapshot(&tree.snapshot());
                split.insert_text(&format!("{}-side", &target[..1]), "t2");
                assert_eq!(leaf_timestamp(&split, &target), Some(known), "{case}");
                assert_eq!(leaf_timestamp(&split, &target[..2]), Some(known), "{case}");
            } else if model.len() > 2 {
                let target_size = (model.len() - 1) * (6 + NODE_WEIGHT);
                if step.is_multiple_of(2) {
                    tree.evict_tenant_by_size(target_size);
                } else {
                    tree.evict_by_tenant(&Arc::from("t1"), target_size);
                }
                let oldest = *model.values().min().expect("non-empty");
                let left = live(&tree);
                let evicted: Vec<u64> = model
                    .iter()
                    .filter(|(name, _)| !left.contains_key(*name))
                    .map(|(_, stamp)| *stamp)
                    .collect();
                assert_eq!(evicted, [oldest], "{case}");
                model.retain(|name, _| left.contains_key(name));
            }
            assert_eq!(live(&tree), model, "{case}");
        }
    }
}
