//! Deterministic 2- and 3-thread concurrency interleavings for `TokenTree`.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Condvar, Mutex as StdMutex,
    },
    thread,
};

use dashmap::try_result::TryResult;

use super::*;

const MAX_WAIT_YIELDS: usize = 5_000_000;

struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

/// Panic-safe multi-party rendezvous gate that wakes waiters on unfinished exit or panic.
struct SyncGate {
    state: StdMutex<(usize, bool, bool)>,
    cvar: Condvar,
    parties: usize,
}

impl SyncGate {
    fn new(parties: usize) -> Self {
        Self {
            state: StdMutex::new((0, false, false)),
            cvar: Condvar::new(),
            parties,
        }
    }

    fn wait(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.2 {
            return false;
        }
        guard.0 += 1;
        if guard.0 >= self.parties {
            guard.1 = true;
            self.cvar.notify_all();
            return true;
        }
        while !guard.1 && !guard.2 {
            guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        !guard.2
    }

    fn abort_if_unfinished(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.1 {
            guard.2 = true;
            self.cvar.notify_all();
        }
    }
}

struct AbortUnfinishedGatesOnDrop<'a>(&'a [&'a SyncGate]);

impl Drop for AbortUnfinishedGatesOnDrop<'_> {
    fn drop(&mut self) {
        for gate in self.0 {
            gate.abort_if_unfinished();
        }
    }
}

fn wait_until(aborted: &AtomicBool, mut pred: impl FnMut() -> bool) -> bool {
    for _ in 0..MAX_WAIT_YIELDS {
        if pred() {
            return true;
        }
        if aborted.load(Ordering::Acquire) {
            return false;
        }
        thread::yield_now();
    }
    pred()
}

fn find_same_shard_tenants(tree: &TokenTree, prefix: &str, count: usize) -> Vec<TenantKey> {
    let first = intern_tenant(&format!("{prefix}_0"));
    let mut found = vec![first.clone()];
    {
        let _hold = tree
            .tenant_token_count
            .entry(SizeKey::from(first.clone()))
            .or_insert(0);
        for i in 1..4096 {
            let name = format!("{prefix}_{i}");
            if matches!(
                tree.tenant_token_count.try_get(name.as_str()),
                TryResult::Locked
            ) {
                found.push(intern_tenant(&name));
                if found.len() == count {
                    break;
                }
            }
        }
    }
    tree.tenant_token_count.remove(&first);
    assert_eq!(
        found.len(),
        count,
        "failed to find {count} same-shard tenants under {prefix}"
    );
    found
}

fn find_distinct_shard_tenant(tree: &TokenTree, hold: &TenantKey, prefix: &str) -> TenantKey {
    let name = {
        let _hold = tree
            .tenant_token_count
            .entry(SizeKey::from(hold.clone()))
            .or_insert(0);
        (0..64)
            .map(|i| format!("{prefix}_{i}"))
            .find(|n| {
                matches!(
                    tree.tenant_token_count.try_get(n.as_str()),
                    TryResult::Absent
                )
            })
            .expect("distinct shard tenant")
    };
    tree.tenant_token_count.remove(hold);
    intern_tenant(&name)
}

fn find_same_shard_root_pages(tree: &TokenTree, base: u32, count: usize) -> Vec<Vec<TokenId>> {
    let first = make_tokens(base, 1);
    let first_key = page_key_of(&first, PAGE_SIZE);
    let mut found = vec![first];
    {
        let _hold = tree.root.children.entry(first_key);
        for i in 1..4096u32 {
            let candidate = make_tokens(base + i * (PAGE_SIZE as u32), 1);
            let key = page_key_of(&candidate, PAGE_SIZE);
            if key != first_key && matches!(tree.root.children.try_get(&key), TryResult::Locked) {
                found.push(candidate);
                if found.len() == count {
                    break;
                }
            }
        }
    }
    assert_eq!(
        found.len(),
        count,
        "failed to find {count} same-shard root pages from base {base}"
    );
    found
}

#[derive(Clone, Copy)]
struct CheckMode {
    forbid_all_zero_rows: bool,
    forbid_empty_nodes: bool,
}

fn assert_token_tree_invariants(
    tree: &TokenTree,
    tracked: &[TenantKey],
    purged: &[TenantKey],
    mode: CheckMode,
) {
    let mut actual: BTreeMap<String, usize> = BTreeMap::new();
    let mut stack: Vec<NodeRef> = vec![Arc::clone(&tree.root)];
    while let Some(parent) = stack.pop() {
        for entry in &parent.children {
            let edge_key = *entry.key();
            let child = Arc::clone(entry.value());
            let tokens = child.tokens.read();
            let len = tokens.len();
            assert!(len >= tree.page_size && len.is_multiple_of(tree.page_size));
            assert_eq!(page_key_of(&tokens, tree.page_size), edge_key);
            assert_eq!(*child.page_key.read(), Some(edge_key));
            assert!(node_parent_is(&child, &parent));
            let upgraded = child
                .parent
                .read()
                .upgrade()
                .expect("reachable child must have live parent");
            assert!(Arc::ptr_eq(&upgraded, &parent));
            if mode.forbid_empty_nodes {
                assert!(
                    !child.is_empty(),
                    "reachable non-root node must never be an empty orphan"
                );
            }
            for tenant_entry in &child.tenant_last_access_time {
                let key = tenant_entry.key();
                assert!(
                    parent.tenant_last_access_time.contains_key(key),
                    "prefix closure violated for tenant {} on edge {edge_key}",
                    key.as_ref()
                );
                *actual.entry(key.as_ref().to_owned()).or_insert(0) += len;
            }
            drop(tokens);
            stack.push(child);
        }
    }

    let expected_total: usize = actual.values().sum();
    assert_eq!(tree.total_token_size(), expected_total);

    let mut seen_keys: BTreeSet<String> = BTreeSet::new();
    for entry in &tree.tenant_token_count {
        let name = entry.key().to_string();
        let counted = *entry.value();
        let real = actual.get(&name).copied().unwrap_or(0);
        assert_eq!(
            counted, real,
            "tenant_token_count mismatch for {name}: counted={counted}, actual={real}"
        );
        if mode.forbid_all_zero_rows {
            assert!(counted > 0, "unexpected zero-count row for tenant {name}");
        }
        seen_keys.insert(name);
    }
    for (name, &real) in &actual {
        assert!(real > 0);
        assert!(
            seen_keys.contains(name),
            "live tenant {name} ({real} tokens) missing from tenant_token_count"
        );
    }

    let mut check_keys: Vec<TenantKey> = tracked.to_vec();
    for entry in &tree.root.tenant_last_access_time {
        check_keys.push(TenantKey::clone(entry.key()));
    }
    for key in &check_keys {
        let in_root = tree.root.tenant_last_access_time.contains_key(key);
        let in_bitset = tree.root_tenants.contains(key.slot());
        assert_eq!(
            in_bitset,
            in_root,
            "root_tenants bitset disagrees with root map for {}",
            key.as_ref()
        );
        let is_live = actual.get(key.as_ref()).copied().unwrap_or(0) > 0;
        assert_eq!(
            in_root,
            is_live,
            "root row presence disagrees with live token sum for {}",
            key.as_ref()
        );
    }

    for key in purged {
        let is_live = actual.get(key.as_ref()).copied().unwrap_or(0) > 0;
        if !is_live {
            assert!(
                !tree.tenant_token_count.contains_key(key),
                "purged tenant {} left a zero-count row",
                key.as_ref()
            );
            assert!(!tree.root.tenant_last_access_time.contains_key(key));
            assert!(!tree.root_tenants.contains(key.slot()));
        }
    }
}

#[test]
fn token_tree_publish_before_credit_pinned_beside_evict_idle_and_size_sweep() {
    for use_size_sweep in [false, true] {
        let tree = TokenTree::new();
        let shard_tenants = find_same_shard_tenants(&tree, "tt_pbc", 2);
        let t_ins = shard_tenants[0].clone();
        let t_peer = shard_tenants[1].clone();
        let t_other = find_distinct_shard_tenant(&tree, &t_peer, "tt_pbc_other");

        let leaf2 = make_tokens(2_000, 1);
        let other_leaf = make_tokens(2_500, 1);
        let leaf2_key = page_key_of(&leaf2, PAGE_SIZE);
        // Pre-insert `other_leaf` with a future stamp before taking `shard_hold` so the test
        // never acquires Rank 1 (`root.children`) under Rank 4 (`tenant_token_count`).
        tree.insert_tokens(&other_leaf, t_other.as_ref());
        let future_stamp = TokenTree::next_stamp().saturating_add(1 << 30);
        let (_, other_node) = root_child_for(&tree, &other_leaf);
        other_node
            .tenant_last_access_time
            .insert(t_other.clone(), future_stamp);
        ensure_root_rows(
            &tree.root_tenants,
            &tree.root.tenant_last_access_time,
            &tree.tenant_token_count,
            &t_ins,
        );

        let aborted = AtomicBool::new(false);
        let insert_done = AtomicBool::new(false);
        let evict_done = AtomicBool::new(false);

        thread::scope(|scope| {
            let _abort = AbortOnPanic(&aborted);
            // Holding `t_peer` locks `t_ins`'s count shard while leaving `root.children` open.
            let shard_hold = tree
                .tenant_token_count
                .entry(SizeKey::from(t_peer.clone()))
                .or_insert(0);

            let inserter = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                let _ = tree.match_and_insert(&leaf2, t_ins.as_ref());
                insert_done.store(true, Ordering::Release);
            });

            let mut leaf2_node: Option<NodeRef> = None;
            let published = wait_until(&aborted, || {
                let TryResult::Present(entry) = tree.root.children.try_get(&leaf2_key) else {
                    return false;
                };
                let state = entry.value().leaf_state.load(Ordering::Acquire);
                if state > 0 && (state & LEAF_EVICTING) == 0 {
                    leaf2_node = Some(Arc::clone(entry.value()));
                    true
                } else {
                    false
                }
            });
            assert!(
                published && !insert_done.load(Ordering::Acquire),
                "inserter did not pause in publish-before-credit with ExtendGuard held"
            );
            let leaf2_node = leaf2_node.expect("cloned leaf2 node");

            let evictor = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                if use_size_sweep {
                    tree.evict_tenant_by_size(0);
                } else {
                    tree.evict_idle(future_stamp);
                }
                evict_done.store(true, Ordering::Release);
            });

            let contended = wait_until(&aborted, || {
                let state = leaf2_node.leaf_state.load(Ordering::Acquire);
                (state & LEAF_EVICTING) != 0 && (state & !LEAF_EVICTING) > 0
            });

            drop(shard_hold);
            tree.tenant_token_count.remove(&t_peer);
            inserter.join().expect("inserter thread");
            evictor.join().expect("evictor thread");
            assert!(
                contended,
                "evictor did not contend on leaf2 EvictGuard during publish-before-credit"
            );
            assert!(evict_done.load(Ordering::Acquire));
        });

        assert_token_tree_invariants(
            &tree,
            &[t_ins.clone(), t_other.clone(), t_peer.clone()],
            &[],
            CheckMode {
                forbid_all_zero_rows: false,
                forbid_empty_nodes: true,
            },
        );
        assert_eq!(tree.tenant_token_size(&tenant(t_ins.as_ref())), 0);
        assert_eq!(
            tree.tenant_token_size(&tenant(t_other.as_ref())),
            if use_size_sweep { 0 } else { PAGE_SIZE }
        );
        tree.remove_tenant_all(&tenant(t_ins.as_ref()));
        tree.remove_tenant_all(&tenant(t_other.as_ref()));
        assert_token_tree_invariants(
            &tree,
            &[t_ins, t_other, t_peer],
            &[],
            CheckMode {
                forbid_all_zero_rows: true,
                forbid_empty_nodes: true,
            },
        );
    }
}

#[test]
fn token_tree_replay_attach_publish_before_credit_beside_evict_and_purge() {
    for use_size_sweep in [false, true] {
        let tree = TokenTree::new();
        let shard_tenants = find_same_shard_tenants(&tree, "tt_replay_pbc", 2);
        let t_ins = shard_tenants[0].clone();
        let t_peer = shard_tenants[1].clone();
        let t_other = find_distinct_shard_tenant(&tree, &t_peer, "tt_replay_other");

        let shared = make_tokens(3_000, 1);
        tree.insert_tokens(&shared, t_other.as_ref());
        ensure_root_rows(
            &tree.root_tenants,
            &tree.root.tenant_last_access_time,
            &tree.tenant_token_count,
            &t_ins,
        );
        let (_, shared_node) = root_child_for(&tree, &shared);

        let aborted = AtomicBool::new(false);
        let select_hit = SyncGate::new(2);
        let release_select = SyncGate::new(2);
        let select_fired = AtomicBool::new(false);
        let insert_done = AtomicBool::new(false);

        thread::scope(|scope| {
            let _abort = AbortOnPanic(&aborted);
            let _gates = AbortUnfinishedGatesOnDrop(&[&select_hit, &release_select]);
            let inserter = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                let _g = AbortUnfinishedGatesOnDrop(&[&select_hit, &release_select]);
                let _ = tree.match_and_insert_with(&shared, |_| {
                    select_fired.store(true, Ordering::Release);
                    select_hit.wait();
                    release_select.wait();
                    Some(t_ins.as_ref())
                });
                assert!(select_fired.load(Ordering::Acquire), "select did not fire");
                insert_done.store(true, Ordering::Release);
            });

            assert!(select_hit.wait());
            let shard_hold = tree
                .tenant_token_count
                .entry(SizeKey::from(t_peer.clone()))
                .or_insert(0);
            release_select.wait();

            let attached = wait_until(&aborted, || {
                shared_node.tenant_last_access_time.contains_key(&t_ins)
                    && shared_node.leaf_state.load(Ordering::Acquire) > 0
            });
            assert!(
                attached && !insert_done.load(Ordering::Acquire),
                "replay_attach_step did not pause between touch_tenant and add_tenant_tokens_ref"
            );

            let evictor = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                if use_size_sweep {
                    tree.evict_tenant_by_size(0);
                } else {
                    tree.evict_idle(u64::MAX);
                }
            });

            let contended = wait_until(&aborted, || {
                let state = shared_node.leaf_state.load(Ordering::Acquire);
                (state & LEAF_EVICTING) != 0 && (state & !LEAF_EVICTING) > 0
            });

            drop(shard_hold);
            tree.tenant_token_count.remove(&t_peer);
            inserter.join().expect("inserter thread");
            evictor.join().expect("evictor thread");
            assert!(
                contended,
                "evictor did not contend on shared_node during replay_attach_step credit"
            );
        });

        assert_token_tree_invariants(
            &tree,
            &[t_ins.clone(), t_other.clone(), t_peer.clone()],
            &[],
            CheckMode {
                forbid_all_zero_rows: false,
                forbid_empty_nodes: true,
            },
        );
        assert_eq!(tree.tenant_token_size(&tenant(t_ins.as_ref())), 0);
        assert_eq!(tree.tenant_token_size(&tenant(t_other.as_ref())), 0);
        tree.remove_tenant_all(&tenant(t_ins.as_ref()));
        tree.remove_tenant_all(&tenant(t_other.as_ref()));
        assert_token_tree_invariants(
            &tree,
            &[t_ins, t_other, t_peer],
            &[],
            CheckMode {
                forbid_all_zero_rows: true,
                forbid_empty_nodes: true,
            },
        );
    }
}

#[test]
fn token_tree_split_boundary_three_thread_match_insert_purge_and_evict_idle() {
    for policy in [EvictionPolicy::Lru, EvictionPolicy::Lfu] {
        for force_split_first in [false, true] {
            let tree = TokenTree::with_policy(policy);
            let shard_tenants = find_same_shard_tenants(&tree, "tt_split3", 3);
            let t_keep = shard_tenants[0].clone();
            let t_purge = shard_tenants[1].clone();
            let t_split = shard_tenants[2].clone();

            let p0 = make_tokens(5_000, 1);
            let mut long_path = p0.clone();
            long_path.extend(make_tokens(5_100, 2));
            let mut fork_path = p0.clone();
            fork_path.extend(make_tokens(5_200, 1));
            let idle_leaf = make_tokens(5_300, 1);

            tree.insert_tokens(&long_path, t_keep.as_ref());
            tree.insert_tokens(&long_path, t_purge.as_ref());
            tree.insert_tokens(&idle_leaf, t_keep.as_ref());
            let cutoff = TokenTree::next_stamp();
            tree.insert_tokens(&long_path, t_keep.as_ref());

            let (p0_key, long_node) = root_child_for(&tree, &p0);
            let aborted = AtomicBool::new(false);
            let at_select = SyncGate::new(2);
            let release_select = SyncGate::new(2);
            let t3_start = SyncGate::new(2);
            let t2_start = SyncGate::new(2);
            let select_fired = AtomicBool::new(false);

            thread::scope(|scope| {
                let _abort = AbortOnPanic(&aborted);
                let _gates = AbortUnfinishedGatesOnDrop(&[
                    &at_select,
                    &release_select,
                    &t3_start,
                    &t2_start,
                ]);
                let t1 = scope.spawn(|| {
                    let _guard = AbortOnPanic(&aborted);
                    let _g = AbortUnfinishedGatesOnDrop(&[&at_select, &release_select]);
                    let _ = tree.match_and_insert_with(&long_path, |_| {
                        select_fired.store(true, Ordering::Release);
                        at_select.wait();
                        release_select.wait();
                        Some(t_split.as_ref())
                    });
                    assert!(select_fired.load(Ordering::Acquire), "select did not fire");
                });

                assert!(at_select.wait());
                let Some(tokens_hold) = long_node.tokens.try_write() else {
                    panic!(
                        "match_and_insert_with must release long_node.tokens read lock before select"
                    );
                };
                let t3 = scope.spawn(|| {
                    let _guard = AbortOnPanic(&aborted);
                    let _g = AbortUnfinishedGatesOnDrop(&[&t3_start]);
                    t3_start.wait();
                    tree.remove_tenant_all(&tenant(t_purge.as_ref()));
                    tree.evict_idle(cutoff);
                });
                let t2 = scope.spawn(|| {
                    let _guard = AbortOnPanic(&aborted);
                    let _g = AbortUnfinishedGatesOnDrop(&[&t2_start]);
                    t2_start.wait();
                    let _ = tree.match_and_insert(&fork_path, t_split.as_ref());
                });

                // Start `t3` first and confirm it holds `root.children`'s shard read lock on `p0_key`
                // while blocked on `long_node.tokens.read()`, then start `t2` and wait for its clone.
                t3_start.wait();
                let t3_parked = wait_until(&aborted, || {
                    !tree.root.tenant_last_access_time.contains_key(&t_purge)
                        && matches!(tree.root.children.try_get_mut(&p0_key), TryResult::Locked)
                });
                t2_start.wait();
                let t2_parked = wait_until(&aborted, || Arc::strong_count(&long_node) >= 4);
                let both_parked = t3_parked && t2_parked;
                if force_split_first {
                    // Complete `t2`'s split before releasing `t1` so replay deterministically hits `LostEdge`.
                    drop(tokens_hold);
                    t2.join().expect("split thread");
                    assert!(
                        !node_parent_is(&long_node, &tree.root),
                        "split thread must reparent long_node before t1 replays"
                    );
                    release_select.wait();
                } else {
                    release_select.wait();
                    drop(tokens_hold);
                    t2.join().expect("split thread");
                }

                t1.join().expect("match_and_insert thread");
                t3.join().expect("purge+evict_idle thread");
                assert!(
                    both_parked,
                    "split and purge threads did not both park on long_node.tokens"
                );
            });

            assert_token_tree_invariants(
                &tree,
                &[t_keep.clone(), t_purge.clone(), t_split.clone()],
                std::slice::from_ref(&t_purge),
                CheckMode {
                    forbid_all_zero_rows: true,
                    forbid_empty_nodes: true,
                },
            );
            let long_hit = tree.match_prefix_with_counts(&long_path);
            assert_eq!(long_hit.matched_token_count, 3 * PAGE_SIZE);
            assert_eq!(long_hit.matched_tenants.len(), 2);
            assert!(
                long_hit
                    .matched_tenants
                    .iter()
                    .any(|t| t.as_ref() == t_split.as_ref()),
                "t_split must own long_path after replay across concurrent split: {:?}",
                long_hit.matched_tenants
            );
            assert!(
                long_hit
                    .matched_tenants
                    .iter()
                    .any(|t| t.as_ref() == t_keep.as_ref()),
                "t_keep must retain ownership of long_path across split and idle sweep: {:?}",
                long_hit.matched_tenants
            );
            assert_eq!(
                tree.tenant_token_count.get(&t_keep).map(|v| *v),
                Some(3 * PAGE_SIZE),
                "t_keep must hold all 3 pages of long_path"
            );
            assert_eq!(
                tree.tenant_token_count.get(&t_split).map(|v| *v),
                Some(4 * PAGE_SIZE),
                "t_split must hold all 4 pages across long_path and fork_path"
            );
            assert_eq!(tree.tenant_token_size(&tenant(t_purge.as_ref())), 0);
            let fork_hit = tree.match_prefix_with_counts(&fork_path);
            assert_eq!(fork_hit.matched_token_count, 2 * PAGE_SIZE);
            assert_eq!(fork_hit.matched_tenants, vec![tenant(t_split.as_ref())]);
            let idle_hit = tree.match_prefix_with_counts(&idle_leaf);
            assert_eq!(idle_hit.matched_token_count, 0);
            assert!(idle_hit.matched_tenants.is_empty());
        }
    }
}

#[test]
fn token_tree_remove_tenant_all_inner_interleaved_with_split_and_survivor_attach() {
    let tree = TokenTree::new();
    let shard_tenants = find_same_shard_tenants(&tree, "tt_purge_cb", 3);
    let t_purge = shard_tenants[0].clone();
    let t_split = shard_tenants[1].clone();
    let t_survive = shard_tenants[2].clone();

    let p0 = make_tokens(6_000, 1);
    let mut long_path = p0.clone();
    long_path.extend(make_tokens(6_100, 2));
    let mut split_path = p0.clone();
    split_path.extend(make_tokens(6_200, 1));
    let shared_leaf = make_tokens(6_300, 1);

    tree.insert_tokens(&long_path, t_purge.as_ref());
    tree.insert_tokens(&shared_leaf, t_purge.as_ref());
    let (shared_key, shared_leaf_node) = root_child_for(&tree, &shared_leaf);

    let at_collect = SyncGate::new(2);
    let split_done = SyncGate::new(2);
    let at_remove = SyncGate::new(2);
    let survivor_done = SyncGate::new(2);
    let split_fired = AtomicBool::new(false);
    let survivor_fired = AtomicBool::new(false);

    thread::scope(|scope| {
        let _gates =
            AbortUnfinishedGatesOnDrop(&[&at_collect, &split_done, &at_remove, &survivor_done]);
        let purger = scope.spawn(|| {
            let _g =
                AbortUnfinishedGatesOnDrop(&[&at_collect, &split_done, &at_remove, &survivor_done]);
            tree.remove_tenant_all_inner(
                &tenant(t_purge.as_ref()),
                |pass| {
                    if pass == 1 && !split_fired.swap(true, Ordering::AcqRel) {
                        at_collect.wait();
                        split_done.wait();
                    }
                },
                || {
                    if split_fired.load(Ordering::Acquire)
                        && shared_leaf_node.is_empty()
                        && !survivor_fired.swap(true, Ordering::AcqRel)
                    {
                        at_remove.wait();
                        survivor_done.wait();
                    }
                },
                |_| {},
            );
            assert!(
                split_fired.load(Ordering::Acquire),
                "after_collect did not fire"
            );
            assert!(
                survivor_fired.load(Ordering::Acquire),
                "after_remove did not fire on emptied shared_leaf_node"
            );
        });

        assert!(at_collect.wait());
        // Split the collected edge before purge begins stripping leaves.
        let _ = tree.match_and_insert(&split_path, t_split.as_ref());
        split_done.wait();

        assert!(at_remove.wait());
        assert!(
            shared_leaf_node.is_empty(),
            "shared_leaf_node must be empty before survivor rescue"
        );
        // Attach a survivor onto the exact emptied leaf before `detach_empty_ancestors` runs.
        let _ = tree.match_and_insert(&shared_leaf, t_survive.as_ref());
        assert!(
            !shared_leaf_node.is_empty(),
            "survivor attach must repopulate the emptied node"
        );
        tree.evict_tenant_by_size(4 * PAGE_SIZE);
        survivor_done.wait();

        purger.join().expect("purger thread");
    });

    assert!(split_fired.load(Ordering::Acquire));
    assert!(survivor_fired.load(Ordering::Acquire));
    assert!(
        tree.root
            .children
            .get(&shared_key)
            .is_some_and(|e| Arc::ptr_eq(e.value(), &shared_leaf_node)),
        "rescued leaf node must stay attached after purger runs detach_empty_ancestors"
    );
    assert_token_tree_invariants(
        &tree,
        &[t_purge.clone(), t_split.clone(), t_survive.clone()],
        std::slice::from_ref(&t_purge),
        CheckMode {
            forbid_all_zero_rows: true,
            forbid_empty_nodes: true,
        },
    );
    assert_eq!(tree.tenant_token_size(&tenant(t_purge.as_ref())), 0);
    assert_eq!(
        tree.tenant_token_size(&tenant(t_split.as_ref())),
        2 * PAGE_SIZE
    );
    assert_eq!(
        tree.tenant_token_size(&tenant(t_survive.as_ref())),
        PAGE_SIZE
    );
    let split_hit = tree.match_prefix_with_counts(&split_path);
    assert_eq!(split_hit.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(split_hit.matched_tenants, vec![tenant(t_split.as_ref())]);
    let shared_hit = tree.match_prefix_with_counts(&shared_leaf);
    assert_eq!(shared_hit.matched_token_count, PAGE_SIZE);
    assert_eq!(shared_hit.matched_tenants, vec![tenant(t_survive.as_ref())]);
}

#[test]
fn token_tree_same_shard_tenants_and_edges_three_thread_schedule_no_deadlock() {
    for policy in [
        EvictionPolicy::Lru,
        EvictionPolicy::Lfu,
        EvictionPolicy::Fifo,
    ] {
        let tree = TokenTree::with_policy(policy);
        let tenants = find_same_shard_tenants(&tree, "tt_same_shard", 3);
        let pages = find_same_shard_root_pages(&tree, 10_000, 3);
        let (t0, t1, t2) = (&tenants[0], &tenants[1], &tenants[2]);

        let mut p0_long = pages[0].clone();
        p0_long.extend(make_tokens(20_000, 2));
        let mut p0_fork = pages[0].clone();
        p0_fork.extend(make_tokens(21_000, 1));
        let mut p1_long = pages[1].clone();
        p1_long.extend(make_tokens(22_000, 1));
        let p2_leaf = pages[2].clone();

        for round in 0..8usize {
            tree.insert_tokens(&p0_long, t0.as_ref());
            tree.insert_tokens(&p1_long, t1.as_ref());
            tree.insert_tokens(&p2_leaf, t2.as_ref());
            let cutoff = if round.is_multiple_of(2) {
                TokenTree::next_stamp()
            } else {
                0
            };

            let gate = SyncGate::new(3);
            thread::scope(|scope| {
                let _gates = AbortUnfinishedGatesOnDrop(&[&gate]);
                let a = scope.spawn(|| {
                    let _g = AbortUnfinishedGatesOnDrop(&[&gate]);
                    gate.wait();
                    let _ = tree.match_and_insert(&p0_fork, t0.as_ref());
                    let _ = tree.match_and_insert(&p1_long, t0.as_ref());
                });
                let b = scope.spawn(|| {
                    let _g = AbortUnfinishedGatesOnDrop(&[&gate]);
                    gate.wait();
                    tree.remove_tenant_all(&tenant(t2.as_ref()));
                    tree.evict_idle(cutoff);
                });
                let c = scope.spawn(|| {
                    let _g = AbortUnfinishedGatesOnDrop(&[&gate]);
                    gate.wait();
                    let _ = tree.match_and_insert(&p0_long, t1.as_ref());
                    tree.evict_tenant_by_size((round % 4 + 1) * PAGE_SIZE);
                });
                a.join().expect("thread a");
                b.join().expect("thread b");
                c.join().expect("thread c");
            });

            // `split_child` racing `detach_empty_ancestors` on `main` can leave an empty suffix
            // until the next idle sweep; accounting, bitset, parent links, and closure stay exact.
            assert_token_tree_invariants(
                &tree,
                &tenants,
                std::slice::from_ref(t2),
                CheckMode {
                    forbid_all_zero_rows: false,
                    forbid_empty_nodes: false,
                },
            );
            tree.evict_idle(0);
            for key in [t0, t1] {
                if tree.tenant_token_size(&tenant(key.as_ref())) == 0 {
                    tree.remove_tenant_all(&tenant(key.as_ref()));
                }
            }
            assert_token_tree_invariants(
                &tree,
                &tenants,
                &tenants,
                CheckMode {
                    forbid_all_zero_rows: true,
                    forbid_empty_nodes: true,
                },
            );
        }
    }
}

#[test]
fn token_tree_clear_inner_interleaved_with_readers_evict_and_post_clear_insert() {
    let tree = TokenTree::new();
    let tenants = find_same_shard_tenants(&tree, "tt_clear", 2);
    let (t0, t1) = (&tenants[0], &tenants[1]);

    let p0 = make_tokens(30_000, 2);
    let p1 = make_tokens(31_000, 2);
    tree.insert_tokens_with_hash(&p0, t0.as_ref(), 0xAA01);
    tree.insert_tokens_with_hash(&p1, t1.as_ref(), 0xAA02);

    let at_mid_clear = SyncGate::new(3);
    let finish_clear = SyncGate::new(3);
    let clear_cb_fired = AtomicBool::new(false);
    let reads_completed = AtomicUsize::new(0);

    thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&at_mid_clear, &finish_clear]);
        let clearer = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&at_mid_clear, &finish_clear]);
            tree.clear_inner(|| {
                clear_cb_fired.store(true, Ordering::Release);
                at_mid_clear.wait();
                finish_clear.wait();
            });
            assert!(
                clear_cb_fired.load(Ordering::Acquire),
                "clear_inner callback did not fire"
            );
        });
        let reader = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&at_mid_clear, &finish_clear]);
            at_mid_clear.wait();
            let r0 = tree.match_prefix_with_counts(&p0);
            assert_eq!(r0.matched_token_count, 0);
            assert!(r0.matched_tenants.is_empty());
            let r1 = tree.match_and_insert_with(&p1, |_| None);
            assert_eq!(r1.matched_token_count, 0);
            assert!(r1.matched_tenants.is_empty());
            assert!(tree.entry_by_hash(0xAA01).is_none());
            for (path, _) in tree.iter_entries() {
                assert!(
                    path.is_empty(),
                    "mid-clear iter_entries must not yield detached child paths"
                );
            }
            reads_completed.fetch_add(1, Ordering::Release);
            finish_clear.wait();
        });
        let evictor = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&at_mid_clear, &finish_clear]);
            at_mid_clear.wait();
            tree.evict_idle(u64::MAX);
            tree.evict_tenant_by_size(0);
            tree.remove_tenant_all(&tenant(t0.as_ref()));
            finish_clear.wait();
        });
        clearer.join().expect("clearer thread");
        reader.join().expect("reader thread");
        evictor.join().expect("evictor thread");
    });

    assert_eq!(reads_completed.load(Ordering::Acquire), 1);
    assert!(tree.root.children.is_empty());
    assert!(tree.root.tenant_last_access_time.is_empty());
    assert!(tree.tenant_token_count.is_empty());
    assert_eq!(tree.total_token_size(), 0);
    assert_eq!(tree.iter_entries().count(), 0);
    assert_token_tree_invariants(
        &tree,
        &tenants,
        &tenants,
        CheckMode {
            forbid_all_zero_rows: true,
            forbid_empty_nodes: true,
        },
    );

    let _ = tree.match_and_insert(&p0, t0.as_ref());
    assert_token_tree_invariants(
        &tree,
        &tenants,
        std::slice::from_ref(t1),
        CheckMode {
            forbid_all_zero_rows: true,
            forbid_empty_nodes: true,
        },
    );
    let post_hit = tree.match_prefix_with_counts(&p0);
    assert_eq!(post_hit.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(post_hit.matched_tenants, vec![tenant(t0.as_ref())]);
    assert_eq!(tree.tenant_token_size(&tenant(t0.as_ref())), 2 * PAGE_SIZE);
}

#[test]
fn token_tree_overflow_bitset_slots_consistent_under_concurrent_purge_and_evict() {
    let tree = TokenTree::new();
    let mut pool = Vec::new();
    for i in 0..96 {
        let key = intern_tenant(&format!("tt_ovf_slot_{i}"));
        if key.slot() >= 64 {
            pool.push(key);
            if pool.len() == 3 {
                break;
            }
        }
    }
    assert_eq!(
        pool.len(),
        3,
        "expected overflow TenantBitset slots (>= 64)"
    );
    let (t_keep, t_purge, t_evict) = (&pool[0], &pool[1], &pool[2]);

    let p0 = make_tokens(40_000, 1);
    let mut shared = p0.clone();
    shared.extend(make_tokens(40_100, 1));
    let mut branch = p0.clone();
    branch.extend(make_tokens(40_200, 1));

    tree.insert_tokens(&shared, t_evict.as_ref());
    tree.insert_tokens(&shared, t_purge.as_ref());
    let cutoff = TokenTree::next_stamp();
    tree.insert_tokens(&shared, t_keep.as_ref());

    let gate = SyncGate::new(3);
    thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&gate]);
        let a = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&gate]);
            gate.wait();
            let _ = tree.match_and_insert(&branch, t_keep.as_ref());
        });
        let b = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&gate]);
            gate.wait();
            tree.remove_tenant_all(&tenant(t_purge.as_ref()));
        });
        let c = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&gate]);
            gate.wait();
            tree.evict_idle(cutoff);
            tree.evict_tenant_by_size(3 * PAGE_SIZE);
        });
        a.join().expect("inserter");
        b.join().expect("purger");
        c.join().expect("evictor");
    });

    assert_token_tree_invariants(
        &tree,
        &pool,
        std::slice::from_ref(t_purge),
        CheckMode {
            forbid_all_zero_rows: false,
            forbid_empty_nodes: true,
        },
    );
    assert_eq!(tree.tenant_token_size(&tenant(t_purge.as_ref())), 0);
    // `evict_idle` racing `t_keep`'s split can leave `t_evict` with its 1-page shared prefix
    // when `t_keep`'s new branch is not yet credited; a quiescent idle sweep finishes it.
    let evict_size = tree.tenant_token_size(&tenant(t_evict.as_ref()));
    assert!(
        evict_size == 0 || evict_size == PAGE_SIZE,
        "unexpected surviving t_evict token count {evict_size}"
    );
    tree.evict_idle(cutoff);
    assert_eq!(tree.tenant_token_size(&tenant(t_evict.as_ref())), 0);
    let keep_size = tree.tenant_token_size(&tenant(t_keep.as_ref()));
    assert!(
        keep_size == 2 * PAGE_SIZE || keep_size == 3 * PAGE_SIZE,
        "unexpected surviving t_keep token count {keep_size}"
    );
    let branch_hit = tree.match_prefix_with_counts(&branch);
    assert_eq!(branch_hit.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(branch_hit.matched_tenants, vec![tenant(t_keep.as_ref())]);
    tree.remove_tenant_all(&tenant(t_evict.as_ref()));
    assert_token_tree_invariants(
        &tree,
        &pool,
        &[t_purge.clone(), t_evict.clone()],
        CheckMode {
            forbid_all_zero_rows: true,
            forbid_empty_nodes: true,
        },
    );
}
