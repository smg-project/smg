//! Deterministic 2- and 3-thread concurrency interleavings for `StringTree`.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Condvar, Mutex as StdMutex,
    },
    thread,
    time::Duration,
};

use dashmap::try_result::TryResult;

use super::*;
use crate::common::SizeKey;

const MAX_WAIT_YIELDS: usize = 5_000_000;
const GATE_TIMEOUT: Duration = Duration::from_secs(10);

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
            let (next, wait_res) = self
                .cvar
                .wait_timeout(guard, GATE_TIMEOUT)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
            if wait_res.timed_out() && !guard.1 && !guard.2 {
                guard.2 = true;
                self.cvar.notify_all();
                panic!("SyncGate timed out after {GATE_TIMEOUT:?} (deadlock or missing hook)");
            }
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

struct ClearInterleaveHooksOnDrop;

impl Drop for ClearInterleaveHooksOnDrop {
    fn drop(&mut self) {
        BEFORE_SPLIT_PARENT_LINK_HOOK.with(|c| *c.borrow_mut() = None);
        AFTER_SPLIT_ATTACH_HOOK.with(|c| *c.borrow_mut() = None);
        BEFORE_EXTEND_PUBLISH_HOOK.with(|c| *c.borrow_mut() = None);
        ON_EXTEND_CONTEND_HOOK.with(|c| *c.borrow_mut() = None);
        AFTER_EVICT_LEAF_CHECK_HOOK.with(|c| *c.borrow_mut() = None);
        AFTER_CLONE_GRAFT_HOOK.with(|c| *c.borrow_mut() = None);
        MERGE_AFTER_CLONE_HOOK.with(|c| *c.borrow_mut() = None);
        hit_state_tests::HIT_GAPS.with(|c| *c.borrow_mut() = (0, None));
        hit_state_tests::FALLBACK_STEPS.with(|c| *c.borrow_mut() = (0, None));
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

fn find_same_shard_tenants(tree: &Tree, prefix: &str, count: usize) -> Vec<TenantKey> {
    let first = intern_tenant(&format!("{prefix}_0"));
    let mut found = vec![first.clone()];
    {
        let _hold = tree
            .tenant_char_count
            .entry(SizeKey::from(first.clone()))
            .or_insert(0);
        for i in 1..4096 {
            let name = format!("{prefix}_{i}");
            if matches!(
                tree.tenant_char_count.try_get(name.as_str()),
                TryResult::Locked
            ) {
                found.push(intern_tenant(&name));
                if found.len() == count {
                    break;
                }
            }
        }
    }
    tree.tenant_char_count.remove(&first);
    assert_eq!(
        found.len(),
        count,
        "failed to find {count} same-shard tenants under {prefix}"
    );
    found
}

fn find_same_shard_chars(
    map: &DashMap<char, NodeRef, CharHasherBuilder>,
    count: usize,
) -> Vec<char> {
    let candidates: Vec<char> = ('a'..='z').chain('A'..='Z').chain('0'..='9').collect();
    for &first in &candidates {
        let mut found = vec![first];
        {
            let _hold = map.entry(first);
            for &ch in &candidates {
                if ch != first && matches!(map.try_get(&ch), TryResult::Locked) {
                    found.push(ch);
                    if found.len() == count {
                        return found;
                    }
                }
            }
        }
    }
    panic!("failed to find {count} same-shard chars");
}

fn assert_string_tree_invariants(tree: &Tree, tracked: &[TenantKey], purged: &[TenantKey]) {
    let mut actual: BTreeMap<String, usize> = BTreeMap::new();
    let mut stack: Vec<NodeRef> = vec![Arc::clone(&tree.root)];
    while let Some(parent) = stack.pop() {
        for entry in &parent.children {
            let edge_ch = *entry.key();
            let child = Arc::clone(entry.value());
            let text = child.text.read();
            let chars = text.char_count();
            assert!(chars > 0, "non-root node must carry non-empty edge text");
            assert_eq!(text.first_char(), Some(edge_ch));
            assert!(node_parent_is(&child, &parent));
            let upgraded = child
                .parent
                .read()
                .as_ref()
                .and_then(Weak::upgrade)
                .expect("reachable child must have live parent");
            assert!(Arc::ptr_eq(&upgraded, &parent));
            assert!(
                !child.is_empty(),
                "reachable non-root node must not be an empty orphan"
            );
            let weight = chars + NODE_WEIGHT;
            for tenant_entry in &child.tenant_last_access_time {
                *actual
                    .entry(tenant_entry.key().as_ref().to_owned())
                    .or_insert(0) += weight;
            }
            drop(text);
            stack.push(child);
        }
    }

    let expected_total: usize = actual.values().sum();
    assert_eq!(tree.total_char_size(), expected_total);

    let mut seen_keys: BTreeSet<String> = BTreeSet::new();
    for entry in &tree.tenant_char_count {
        let name = entry.key().to_string();
        let counted = *entry.value();
        let real = actual.get(&name).copied().unwrap_or(0);
        assert_eq!(
            counted, real,
            "tenant_char_count mismatch for {name}: counted={counted}, actual={real}"
        );
        seen_keys.insert(name);
    }
    for (name, &real) in &actual {
        assert!(real > 0);
        assert!(
            seen_keys.contains(name),
            "live tenant {name} ({real} chars) missing from tenant_char_count"
        );
    }

    for key in tracked {
        let in_root = tree.root.tenant_last_access_time.contains_key(key);
        let in_bitset = tree.root_tenants.contains(key.slot());
        assert_eq!(
            in_bitset,
            in_root,
            "root_tenants bitset disagrees with root map for {}",
            key.as_ref()
        );
    }

    for key in purged {
        assert!(
            !actual.contains_key(key.as_ref()),
            "purged tenant {} still owns reachable nodes",
            key.as_ref()
        );
        assert!(
            !tree.tenant_char_count.contains_key(key),
            "purged tenant {} left a count row",
            key.as_ref()
        );
        assert!(!tree.root.tenant_last_access_time.contains_key(key));
        assert!(!tree.root_tenants.contains(key.slot()));
    }
}

#[test]
fn string_tree_same_shard_dashmap_lock_order_torture_three_threads() {
    for mode_idx in 0..3usize {
        let tree = Tree::new();
        let tenants = find_same_shard_tenants(&tree, "st_shard_dag", 3);
        let (t_a, t_b, t_c) = (&tenants[0], &tenants[1], &tenants[2]);
        let chars = find_same_shard_chars(&tree.root.children, 2);
        let (ch_a, ch_b) = (chars[0], chars[1]);

        let shared_a = format!("{ch_a}shared_tail");
        let fork_a = format!("{ch_a}shared_branch");
        let leaf_b = format!("{ch_b}evict_leaf");
        let mut extra_chars = ('a'..='z').filter(|&c| c != ch_a && c != ch_b);
        let anchor_ch = extra_chars.next().expect("anchor char");
        let purge_ch = extra_chars.next().expect("purge char");
        let anchor_a = format!("{anchor_ch}_anchor_distinct");
        let purge_leaf = format!("{purge_ch}_purge_leaf");

        tree.insert_text(&leaf_b, t_b.as_ref());
        let cutoff = Tree::next_stamp();
        tree.insert_text(&shared_a, t_b.as_ref());
        tree.insert_text(&anchor_a, t_a.as_ref());
        tree.insert_text(&purge_leaf, t_c.as_ref());

        let node_a = Arc::clone(tree.root.children.get(&ch_a).expect("ch_a").value());
        let node_b = Arc::clone(tree.root.children.get(&ch_b).expect("ch_b").value());
        let aborted = AtomicBool::new(false);
        let t3_started = SyncGate::new(2);
        let t3_saw_locked = AtomicBool::new(false);

        thread::scope(|scope| {
            let _abort = AbortOnPanic(&aborted);
            let _gates = AbortUnfinishedGatesOnDrop(&[&t3_started]);
            // Park Thread 2 past BFS on `node_b` before locking the shared count shard.
            let b_refs_before = Arc::strong_count(&node_b);
            let b_text_hold = node_b.text.write();
            let t2 = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                match mode_idx {
                    0 => tree.evict_idle(cutoff),
                    1 => tree.evict_tenant_by_size(
                        shared_a.len() + anchor_a.len() + purge_leaf.len() + 3 * NODE_WEIGHT,
                    ),
                    _ => tree.evict_by_tenant(&tenant(t_b.as_ref()), shared_a.len() + NODE_WEIGHT),
                }
            });

            let t2_parked = if mode_idx < 2 {
                wait_until(&aborted, || {
                    (node_b.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING) != 0
                })
            } else {
                wait_until(&aborted, || Arc::strong_count(&node_b) > b_refs_before)
            };
            assert!(t2_parked, "mode {mode_idx}: evictor did not park on node_b");

            let count_shard_hold = match tree.tenant_char_count.try_get_mut(t_c) {
                TryResult::Present(guard) => guard,
                TryResult::Locked => {
                    panic!("mode {mode_idx}: count shard already locked while node_b.text is held");
                }
                TryResult::Absent => panic!("mode {mode_idx}: t_c count entry missing"),
            };
            drop(b_text_hold);

            let t2_on_count_shard = wait_until(&aborted, || node_b.text.try_write().is_none());
            assert!(
                t2_on_count_shard,
                "mode {mode_idx}: evictor did not hold node_b.text.read() on shared count shard"
            );

            // Thread 1 locks `root.children` (`ch_a`/`ch_b` shard) -> `node_a.text` -> count shard.
            let t1 = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                let _ = tree.match_and_insert(&fork_a, t_a.as_ref());
            });
            let t1_blocked = wait_until(&aborted, || {
                node_a.text.try_read().is_none()
                    && matches!(tree.root.children.try_get(&ch_b), TryResult::Locked)
            });

            // Thread 3 observes `t1`'s shared `root.children` shard lock before entering `match_and_insert`.
            let t3 = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                let _g = AbortUnfinishedGatesOnDrop(&[&t3_started]);
                if matches!(tree.root.children.try_get(&ch_b), TryResult::Locked) {
                    t3_saw_locked.store(true, Ordering::Release);
                }
                t3_started.wait();
                let _ = tree.match_and_insert(&leaf_b, t_a.as_ref());
            });
            assert!(t3_started.wait());

            drop(count_shard_hold);
            t1.join().expect("split thread");
            t2.join().expect("evict thread");
            t3.join().expect("same-shard insert thread");
            assert!(
                t1_blocked,
                "mode {mode_idx}: split thread did not block holding root.children + node_a.text"
            );
            assert!(
                t3_saw_locked.load(Ordering::Acquire),
                "mode {mode_idx}: t3 did not observe shared root.children shard locked by t1"
            );
        });

        tree.remove_tenant_all(&tenant(t_c.as_ref()));
        assert_string_tree_invariants(&tree, &tenants, std::slice::from_ref(t_c));
        let fork_hit = tree.match_prefix_with_counts(&fork_a);
        assert_eq!(fork_hit.matched_char_count, fork_a.len());
        assert_eq!(fork_hit.matched_tenants, vec![tenant(t_a.as_ref())]);
        let shared_prefix_len = format!("{ch_a}shared_").len();
        let shared_hit = tree.match_prefix_with_counts(&shared_a);
        assert!(
            shared_hit.matched_char_count == shared_a.len()
                || shared_hit.matched_char_count == shared_prefix_len,
            "mode {mode_idx}: unexpected shared_a match length {}",
            shared_hit.matched_char_count
        );
        assert!(!shared_hit.matched_tenants.is_empty());
        let tb_refreshed_stamp = tree
            .root
            .children
            .get(&ch_b)
            .and_then(|e| e.value().tenant_last_access_time.get(t_b));
        let leaf_b_hit = tree.match_prefix_with_counts(&leaf_b);
        assert_eq!(leaf_b_hit.matched_char_count, leaf_b.len());
        if mode_idx == 0 {
            if let Some(stamp) = tb_refreshed_stamp {
                assert!(
                    stamp >= cutoff,
                    "idle mode retained stale t_b on leaf_b (stamp {stamp} < cutoff {cutoff})"
                );
                let mut got = leaf_b_hit.matched_tenants;
                got.sort_unstable();
                let mut expected = vec![tenant(t_a.as_ref()), tenant(t_b.as_ref())];
                expected.sort_unstable();
                assert_eq!(got, expected);
            } else {
                assert_eq!(leaf_b_hit.matched_tenants, vec![tenant(t_a.as_ref())]);
            }
        } else {
            assert_eq!(leaf_b_hit.matched_tenants, vec![tenant(t_a.as_ref())]);
        }
    }
}

#[test]
fn string_tree_split_hooks_pinned_beside_reader_evict_idle_and_size_sweep() {
    for use_size_sweep in [false, true] {
        let tree = Tree::new();
        let t_bystander = intern_tenant("st_split_bystander");
        let t_old = intern_tenant("st_split_old");
        let t_new = intern_tenant("st_split_new");

        let gate_ch = {
            let _hold = tree.root.children.entry('s');
            ('a'..='z')
                .find(|&c| c != 's' && matches!(tree.root.children.try_get(&c), TryResult::Absent))
                .expect("distinct root shard char")
        };
        let gate_parent = format!("{gate_ch}_gate_parent");
        let gate_leaf_path = format!("{gate_parent}_leaf");
        let gate_keep_path = format!("{gate_parent}_keep");

        // Depth-2 `older_leaf` is oldest and deeper than `target`; sibling `gate_keep_path` keeps
        // `gate_parent` non-leaf for `t_old` so evicting `older_leaf` never scans `root.children`.
        tree.insert_text(&gate_leaf_path, t_old.as_ref());
        tree.insert_text("shared_prefix_tail", t_old.as_ref());
        let cutoff = Tree::next_stamp();
        tree.insert_text(&gate_keep_path, t_old.as_ref());
        tree.insert_text("shared_prefix_tail", t_bystander.as_ref());

        let gate_parent_node = Arc::clone(tree.root.children.get(&gate_ch).expect("gate").value());
        let older_leaf = Arc::clone(gate_parent_node.children.get(&'l').expect("leaf").value());
        let target = Arc::clone(tree.root.children.get(&'s').expect("s edge").value());
        let size_budget = 2 * (gate_parent.len() + NODE_WEIGHT);

        let aborted = AtomicBool::new(false);
        let reader_in_hit = Arc::new(SyncGate::new(2));
        let release_reader = Arc::new(SyncGate::new(2));
        let at_split_link = Arc::new(SyncGate::new(2));
        let release_split_link = Arc::new(SyncGate::new(2));
        let at_split_attach = Arc::new(SyncGate::new(2));
        let release_split_attach = Arc::new(SyncGate::new(2));
        let reader_hook_fired = Arc::new(AtomicBool::new(false));
        let fallback_steps = Arc::new(AtomicUsize::new(0));
        let hook_hits = Arc::new(AtomicUsize::new(0));

        thread::scope(|scope| {
            let _abort = AbortOnPanic(&aborted);
            let _gates = AbortUnfinishedGatesOnDrop(&[
                &reader_in_hit,
                &release_reader,
                &at_split_link,
                &release_split_link,
                &at_split_attach,
                &release_split_attach,
            ]);

            // Pause `reader` inside `finish_fast_hit` on `target` before the split starts.
            let reader = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                let _g = AbortUnfinishedGatesOnDrop(&[&reader_in_hit, &release_reader]);
                let _clear = ClearInterleaveHooksOnDrop;
                let r_in = Arc::clone(&reader_in_hit);
                let r_rel = Arc::clone(&release_reader);
                let r_fired = Arc::clone(&reader_hook_fired);
                let fb_steps = Arc::clone(&fallback_steps);
                hit_state_tests::HIT_GAPS.with(|c| {
                    *c.borrow_mut() = (
                        0,
                        Some(Box::new(move || {
                            r_fired.store(true, Ordering::Release);
                            r_in.wait();
                            r_rel.wait();
                        })),
                    );
                });
                hit_state_tests::FALLBACK_STEPS.with(|c| {
                    *c.borrow_mut() = (
                        0,
                        Some(Box::new(move || {
                            fb_steps.fetch_add(1, Ordering::AcqRel);
                        })),
                    );
                });
                let hit = tree.match_prefix_with_counts("shared_prefix_");
                assert!(
                    reader_hook_fired.load(Ordering::Acquire),
                    "reader HIT_GAPS hook did not fire"
                );
                hit
            });
            assert!(reader_in_hit.wait());

            // Park `evictor` past BFS on `older_leaf` so `target` is already queued in its pass.
            let older_text_hold = older_leaf.text.write();
            let evictor = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                if use_size_sweep {
                    tree.evict_tenant_by_size(size_budget);
                } else {
                    tree.evict_idle(cutoff);
                }
            });
            let evictor_on_gate = wait_until(&aborted, || {
                (older_leaf.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING) != 0
            });
            assert!(
                evictor_on_gate,
                "evictor did not reach older_leaf after BFS"
            );

            // Start `splitter` and pin it at `BEFORE_SPLIT_PARENT_LINK_HOOK` holding `target.text`.
            let splitter = scope.spawn(|| {
                let _guard = AbortOnPanic(&aborted);
                let _g = AbortUnfinishedGatesOnDrop(&[
                    &at_split_link,
                    &release_split_link,
                    &at_split_attach,
                    &release_split_attach,
                ]);
                let _clear = ClearInterleaveHooksOnDrop;
                let link_a = Arc::clone(&at_split_link);
                let link_r = Arc::clone(&release_split_link);
                let att_a = Arc::clone(&at_split_attach);
                let att_r = Arc::clone(&release_split_attach);
                let hits = Arc::clone(&hook_hits);
                let hits_attach = Arc::clone(&hook_hits);
                BEFORE_SPLIT_PARENT_LINK_HOOK.with(|c| {
                    *c.borrow_mut() = Some(Box::new(move |_| {
                        hits.fetch_add(1, Ordering::AcqRel);
                        link_a.wait();
                        link_r.wait();
                    }));
                });
                AFTER_SPLIT_ATTACH_HOOK.with(|c| {
                    *c.borrow_mut() = Some(Box::new(move || {
                        if hits_attach.load(Ordering::Acquire) > 0 {
                            hits_attach.fetch_add(1, Ordering::AcqRel);
                            att_a.wait();
                            att_r.wait();
                        }
                    }));
                });
                tree.insert_text("shared_prefix_other", t_new.as_ref());
                assert_eq!(
                    hook_hits.load(Ordering::Acquire),
                    2,
                    "both split hooks must fire"
                );
            });
            assert!(at_split_link.wait());
            assert!(
                target.text.try_read().is_none(),
                "splitter must hold target.text write lock at BEFORE_SPLIT_PARENT_LINK_HOOK"
            );

            // Release `older_leaf` so `evictor` advances to `target` and blocks on `splitter`'s
            // `target.text` write lock while `reader` is also pinned on `target`.
            drop(older_text_hold);
            let evictor_on_target = wait_until(&aborted, || {
                (target.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING) != 0
            });
            assert!(
                evictor_on_target,
                "evictor did not block on target during BEFORE_SPLIT_PARENT_LINK_HOOK"
            );
            release_split_link.wait();

            assert!(at_split_attach.wait());
            // `target.text` is now truncated and reparented while `root.children` still holds old edge.
            {
                let Some(text_guard) = target.text.try_read() else {
                    panic!(
                        "splitter must release target.text write lock before AFTER_SPLIT_ATTACH_HOOK"
                    );
                };
                assert_eq!(text_guard.as_str(), "tail");
            }
            let evicted_truncated = wait_until(&aborted, || {
                !target.tenant_last_access_time.contains_key(&t_old)
            });
            assert!(
                evicted_truncated,
                "evictor did not strip t_old from truncated target at AFTER_SPLIT_ATTACH_HOOK"
            );
            // Resume `reader` so `finish_fast_hit` observes stale `partial_parent` and falls back.
            release_reader.wait();
            release_split_attach.wait();

            let hit = reader.join().expect("reader thread");
            assert_eq!(hit.matched_char_count, "shared_prefix_".len());
            assert!(
                hit.matched_tenants
                    .iter()
                    .any(|t| t.as_ref() == t_new.as_ref()),
                "use_size_sweep={use_size_sweep}: fallback hit must read replacement prefix owning t_new: {:?}",
                hit.matched_tenants
            );
            assert!(
                fallback_steps.load(Ordering::Acquire) > 0,
                "use_size_sweep={use_size_sweep}: stale partial_parent must force match_prefix_held fallback"
            );
            splitter.join().expect("splitter thread");
            evictor.join().expect("evictor thread");
        });

        assert_eq!(hook_hits.load(Ordering::Acquire), 2);
        assert!(reader_hook_fired.load(Ordering::Acquire));

        assert_string_tree_invariants(&tree, &[t_bystander, t_old, t_new], &[]);
    }
}

#[test]
fn string_tree_match_and_insert_select_boundary_beside_all_eviction_paths() {
    for evict_kind in 0..3usize {
        let tree = Tree::new();
        let t_old = intern_tenant("st_sel_old");
        let t_new = intern_tenant("st_sel_new");
        let prompt = "select_boundary_prefix";
        tree.insert_text(prompt, t_old.as_ref());

        let at_select = SyncGate::new(2);
        let evict_done = SyncGate::new(2);
        let select_fired = AtomicBool::new(false);

        let result = thread::scope(|scope| {
            let _gates = AbortUnfinishedGatesOnDrop(&[&at_select, &evict_done]);
            let inserter = scope.spawn(|| {
                let _g = AbortUnfinishedGatesOnDrop(&[&at_select, &evict_done]);
                let out = tree.match_and_insert_with(prompt, |hit| {
                    assert_eq!(hit.matched_char_count, prompt.len());
                    assert_eq!(hit.tenant.as_ref(), t_old.as_ref());
                    assert_eq!(hit.matched_tenants, vec![tenant(t_old.as_ref())]);
                    select_fired.store(true, Ordering::Release);
                    at_select.wait();
                    evict_done.wait();
                    Some(t_new.as_ref())
                });
                assert!(select_fired.load(Ordering::Acquire), "select did not fire");
                out
            });

            assert!(at_select.wait());
            // Draw cutoff after the match walk's sampled restamp so `evict_idle` always evicts `t_old`.
            let cutoff = Tree::next_stamp();
            match evict_kind {
                0 => tree.evict_idle(cutoff),
                1 => tree.evict_tenant_by_size(0),
                _ => tree.evict_by_tenant(&tenant(t_old.as_ref()), 0),
            }
            if evict_kind < 2 {
                assert!(
                    tree.root.children.is_empty(),
                    "evict_kind={evict_kind} must detach emptied leaf before inserter replays"
                );
            }
            evict_done.wait();

            inserter.join().expect("match_and_insert_with thread")
        });

        assert_eq!(result.matched_char_count, prompt.len());
        assert_eq!(result.tenant.as_ref(), t_old.as_ref());
        assert_eq!(result.matched_tenants, vec![tenant(t_old.as_ref())]);
        assert_string_tree_invariants(&tree, &[t_old, t_new.clone()], &[]);
        let after = tree.match_prefix_with_counts(prompt);
        assert_eq!(after.matched_char_count, prompt.len());
        assert_eq!(after.tenant.as_ref(), t_new.as_ref());
        assert_eq!(after.matched_tenants, vec![tenant(t_new.as_ref())]);
    }
}

#[test]
fn string_tree_evict_leaf_hook_pinned_beside_extend_publish_and_reader() {
    let tree = Tree::new();
    let t0 = intern_tenant("st_ev_ext_0");
    let t1 = intern_tenant("st_ev_ext_1");
    tree.insert_text("base", t0.as_ref());
    tree.insert_text("other_branch", t1.as_ref());
    let base_node = Arc::clone(tree.root.children.get(&'b').expect("b").value());

    let aborted = AtomicBool::new(false);
    let at_evict_leaf = Arc::new(SyncGate::new(2));
    let release_evict = Arc::new(SyncGate::new(2));
    let reader_in_hit = Arc::new(SyncGate::new(2));
    let release_reader = Arc::new(SyncGate::new(2));
    let evict_hook_fired = Arc::new(AtomicBool::new(false));
    let contend_hook_fired = Arc::new(AtomicBool::new(false));
    let reader_hook_fired = Arc::new(AtomicBool::new(false));
    let fallback_steps = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        let _abort = AbortOnPanic(&aborted);
        let _gates = AbortUnfinishedGatesOnDrop(&[
            &at_evict_leaf,
            &release_evict,
            &reader_in_hit,
            &release_reader,
        ]);
        let evictor = scope.spawn(|| {
            let _guard = AbortOnPanic(&aborted);
            let _g = AbortUnfinishedGatesOnDrop(&[&at_evict_leaf, &release_evict]);
            let _clear = ClearInterleaveHooksOnDrop;
            let ev_a = Arc::clone(&at_evict_leaf);
            let ev_r = Arc::clone(&release_evict);
            let fired = Arc::clone(&evict_hook_fired);
            AFTER_EVICT_LEAF_CHECK_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move || {
                    fired.store(true, Ordering::Release);
                    ev_a.wait();
                    ev_r.wait();
                }));
            });
            tree.evict_tenant_by_size("other_branch".len() + NODE_WEIGHT);
            assert!(
                evict_hook_fired.load(Ordering::Acquire),
                "AFTER_EVICT_LEAF_CHECK_HOOK did not fire"
            );
        });

        assert!(at_evict_leaf.wait());
        assert_ne!(
            base_node.leaf_state.load(Ordering::Acquire) & LEAF_EVICTING,
            0,
            "evictor must hold EvictGuard on base_node at AFTER_EVICT_LEAF_CHECK_HOOK"
        );

        // Park `reader` inside `finish_fast_hit` on `base_node` before eviction and extension run.
        let reader = scope.spawn(|| {
            let _guard = AbortOnPanic(&aborted);
            let _g = AbortUnfinishedGatesOnDrop(&[&reader_in_hit, &release_reader]);
            let _clear = ClearInterleaveHooksOnDrop;
            let r_in = Arc::clone(&reader_in_hit);
            let r_rel = Arc::clone(&release_reader);
            let r_fired = Arc::clone(&reader_hook_fired);
            let fb_steps = Arc::clone(&fallback_steps);
            hit_state_tests::HIT_GAPS.with(|c| {
                *c.borrow_mut() = (
                    0,
                    Some(Box::new(move || {
                        r_fired.store(true, Ordering::Release);
                        r_in.wait();
                        r_rel.wait();
                    })),
                );
            });
            hit_state_tests::FALLBACK_STEPS.with(|c| {
                *c.borrow_mut() = (
                    0,
                    Some(Box::new(move || {
                        fb_steps.fetch_add(1, Ordering::AcqRel);
                    })),
                );
            });
            let hit = tree.match_prefix_with_counts("base_extended");
            assert!(
                reader_hook_fired.load(Ordering::Acquire),
                "reader HIT_GAPS hook did not fire"
            );
            hit
        });
        assert!(reader_in_hit.wait());

        let extender = scope.spawn(|| {
            let _guard = AbortOnPanic(&aborted);
            let _clear = ClearInterleaveHooksOnDrop;
            let c_fired = Arc::clone(&contend_hook_fired);
            ON_EXTEND_CONTEND_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move || {
                    c_fired.store(true, Ordering::Release);
                }));
            });
            let _ = tree.match_and_insert("base_extended", t0.as_ref());
            assert!(
                contend_hook_fired.load(Ordering::Acquire),
                "ON_EXTEND_CONTEND_HOOK did not fire"
            );
        });

        // Bounded spin avoids hanging if the hook never fires; always release evictor first.
        let contended = wait_until(&aborted, || contend_hook_fired.load(Ordering::Acquire));
        release_evict.wait();
        evictor.join().expect("evictor thread");
        extender.join().expect("extender thread");

        // Resume `reader` after eviction and `"base_extended"` publication complete.
        release_reader.wait();
        let hit = reader.join().expect("reader thread");
        assert_eq!(hit.matched_char_count, "base_extended".len());
        assert_eq!(hit.tenant.as_ref(), t0.as_ref());
        assert_eq!(hit.matched_tenants, vec![tenant(t0.as_ref())]);
        assert!(
            fallback_steps.load(Ordering::Acquire) > 0,
            "evicted or extended base_node must force match_prefix_held fallback"
        );
        assert!(
            contended,
            "extender did not hit ON_EXTEND_CONTEND_HOOK while evictor held EvictGuard"
        );
    });

    assert!(evict_hook_fired.load(Ordering::Acquire));
    assert!(contend_hook_fired.load(Ordering::Acquire));
    assert!(reader_hook_fired.load(Ordering::Acquire));
    assert_eq!(
        tree.prefix_match_tenant("base_extended", t0.as_ref()),
        "base_extended"
    );
    let post_hit = tree.match_prefix_with_counts("base_extended");
    assert_eq!(post_hit.matched_char_count, "base_extended".len());
    assert_eq!(post_hit.matched_tenants, vec![tenant(t0.as_ref())]);
    assert_string_tree_invariants(&tree, &[t0, t1], &[]);
}

#[test]
fn string_tree_merge_tree_after_clone_hook_pinned_beside_split_and_evict() {
    let dest = Tree::new();
    let remote = Tree::new();
    let t_dest = intern_tenant("st_merge_dest");
    let t_split = intern_tenant("st_merge_split");
    let t_remote = intern_tenant("st_merge_remote");

    dest.insert_text("common_root_alpha", t_dest.as_ref());
    dest.insert_text("stale_leaf", t_dest.as_ref());
    let cutoff = Tree::next_stamp();
    dest.insert_text("common_root_alpha", t_dest.as_ref());

    remote.insert_text("common_root_gamma", t_remote.as_ref());
    remote.insert_text("remote_only_path", t_remote.as_ref());

    let at_mid_merge = Arc::new(SyncGate::new(3));
    let release_merge = Arc::new(SyncGate::new(3));
    let hook_fired = Arc::new(AtomicBool::new(false));
    let splitter_split_hits = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        let _gates = AbortUnfinishedGatesOnDrop(&[&at_mid_merge, &release_merge]);
        let merger = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&at_mid_merge, &release_merge]);
            let _clear = ClearInterleaveHooksOnDrop;
            let m_a = Arc::clone(&at_mid_merge);
            let m_r = Arc::clone(&release_merge);
            let fired = Arc::clone(&hook_fired);
            // Pause inside `merge_nodes` after splitting `common_root_` and cloning `gamma`,
            // overlapping a real destination split and idle eviction with live `merge_nodes`.
            AFTER_CLONE_GRAFT_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move || {
                    if !fired.swap(true, Ordering::AcqRel) {
                        m_a.wait();
                        m_r.wait();
                    }
                }));
            });
            dest.merge_tree(&remote);
            assert!(
                hook_fired.load(Ordering::Acquire),
                "AFTER_CLONE_GRAFT_HOOK did not fire inside merge_nodes"
            );
        });

        let splitter = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&at_mid_merge, &release_merge]);
            let _clear = ClearInterleaveHooksOnDrop;
            let split_hits = Arc::clone(&splitter_split_hits);
            BEFORE_SPLIT_PARENT_LINK_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move |_| {
                    split_hits.fetch_add(1, Ordering::AcqRel);
                }));
            });
            at_mid_merge.wait();
            // `"common_branch"` splits `common_root_` at `"common_"` while `merge_nodes` is mid-graft.
            let _ = dest.match_and_insert("common_branch", t_split.as_ref());
            let _ = dest.match_and_insert("common_root_alphax", t_split.as_ref());
            release_merge.wait();
        });

        let evictor = scope.spawn(|| {
            let _g = AbortUnfinishedGatesOnDrop(&[&at_mid_merge, &release_merge]);
            at_mid_merge.wait();
            dest.evict_idle(cutoff);
            release_merge.wait();
        });

        merger.join().expect("merger thread");
        splitter.join().expect("splitter thread");
        evictor.join().expect("evictor thread");
    });

    assert!(hook_fired.load(Ordering::Acquire));
    assert!(
        splitter_split_hits.load(Ordering::Acquire) > 0,
        "splitter must actually split a destination node while merge_nodes is paused"
    );
    for (expected, owner) in [
        ("common_root_alpha", t_dest.as_ref()),
        ("common_root_alphax", t_split.as_ref()),
        ("common_branch", t_split.as_ref()),
        ("common_root_gamma", t_remote.as_ref()),
        ("remote_only_path", t_remote.as_ref()),
    ] {
        assert_eq!(
            dest.prefix_match_tenant(expected, owner),
            expected,
            "missing expected merged/live path {expected} for {owner}"
        );
    }
    assert_string_tree_invariants(&dest, &[t_dest, t_split, t_remote], &[]);
    let stale_hit = dest.match_prefix_with_counts("stale_leaf");
    assert_eq!(stale_hit.matched_char_count, 0);
    assert!(stale_hit.matched_tenants.is_empty());
}

#[test]
fn string_tree_merge_tree_quiesce_waits_for_remote_mutation_without_deadlock() {
    let dest = Tree::new();
    let remote = Tree::new();
    let t_rem = intern_tenant("st_quiesce_rem");
    let t_dest = intern_tenant("st_quiesce_dest");

    remote.insert_text("quiesce_prefix_a", t_rem.as_ref());
    dest.insert_text("dest_existing", t_dest.as_ref());

    let aborted = AtomicBool::new(false);
    let at_split = Arc::new(SyncGate::new(2));
    let release_split = Arc::new(SyncGate::new(2));
    let split_hook_fired = Arc::new(AtomicBool::new(false));
    let dest_written = AtomicBool::new(false);

    thread::scope(|scope| {
        let _abort = AbortOnPanic(&aborted);
        let _gates = AbortUnfinishedGatesOnDrop(&[&at_split, &release_split]);
        let remote_writer = scope.spawn(|| {
            let _guard = AbortOnPanic(&aborted);
            let _g = AbortUnfinishedGatesOnDrop(&[&at_split, &release_split]);
            let _clear = ClearInterleaveHooksOnDrop;
            let s_a = Arc::clone(&at_split);
            let s_r = Arc::clone(&release_split);
            let fired = Arc::clone(&split_hook_fired);
            BEFORE_SPLIT_PARENT_LINK_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move |_| {
                    fired.store(true, Ordering::Release);
                    s_a.wait();
                    s_r.wait();
                }));
            });
            remote.insert_text("quiesce_prefix_b", t_rem.as_ref());
            assert!(
                split_hook_fired.load(Ordering::Acquire),
                "BEFORE_SPLIT_PARENT_LINK_HOOK did not fire"
            );
        });

        assert!(at_split.wait());
        let merger = scope.spawn(|| {
            let _guard = AbortOnPanic(&aborted);
            dest.merge_tree(&remote);
        });

        // Wait until `clone_remote_for_merge` exhausts optimistic retries and blocks on quiesce.
        let waiting = wait_until(&aborted, || {
            remote.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0
        });
        // Verify `dest` accepts concurrent writes while `merger` is blocked on remote quiesce.
        let dest_writer = scope.spawn(|| {
            let _guard = AbortOnPanic(&aborted);
            let _ = dest.match_and_insert("dest_concurrent", t_dest.as_ref());
            dest_written.store(true, Ordering::Release);
        });
        let dest_completed = wait_until(&aborted, || dest_written.load(Ordering::Acquire));
        release_split.wait();

        remote_writer.join().expect("remote writer");
        merger.join().expect("merger");
        dest_writer.join().expect("dest writer");
        assert!(split_hook_fired.load(Ordering::Acquire));
        assert!(waiting, "merge_tree did not enter remote quiesce wait");
        assert!(
            dest_completed,
            "dest_writer did not complete while merger waited on remote quiesce"
        );
    });

    for (expected, owner) in [
        ("quiesce_prefix_a", t_rem.as_ref()),
        ("quiesce_prefix_b", t_rem.as_ref()),
        ("dest_concurrent", t_dest.as_ref()),
    ] {
        assert_eq!(
            dest.prefix_match_tenant(expected, owner),
            expected,
            "missing expected merged/dest path {expected} for {owner}"
        );
    }
    assert_string_tree_invariants(&remote, std::slice::from_ref(&t_rem), &[]);
    assert_string_tree_invariants(&dest, &[t_dest, t_rem], &[]);
}

#[test]
fn string_tree_clear_inner_interleaved_with_readers_evict_and_post_clear_insert() {
    let tree = Tree::new();
    let tenants = find_same_shard_tenants(&tree, "st_clear", 2);
    let (t0, t1) = (&tenants[0], &tenants[1]);

    tree.insert_text_with_hash("alpha_clear_path", t0.as_ref(), 0xBB01);
    tree.insert_text_with_hash("beta_clear_path", t1.as_ref(), 0xBB02);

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
            let r0 = tree.match_prefix_with_counts("alpha_clear_path");
            assert_eq!(r0.matched_char_count, 0);
            assert!(r0.matched_tenants.is_empty());
            let r1 = tree.match_and_insert_with("beta_clear_path", |_| None);
            assert_eq!(r1.matched_char_count, 0);
            assert!(r1.matched_tenants.is_empty());
            assert!(tree.entry_by_hash(0xBB01).is_none());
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
    assert!(tree.tenant_char_count.is_empty());
    assert_eq!(tree.total_char_size(), 0);
    assert_eq!(tree.iter_entries().count(), 0);
    assert_string_tree_invariants(&tree, &tenants, &tenants);

    let _ = tree.match_and_insert("fresh_after_clear", t0.as_ref());
    assert_string_tree_invariants(&tree, &tenants, std::slice::from_ref(t1));
    assert_eq!(
        tree.prefix_match_tenant("fresh_after_clear", t0.as_ref()),
        "fresh_after_clear"
    );
    assert_eq!(
        tree.tenant_char_count.get(t0).map(|v| *v),
        Some("fresh_after_clear".len() + NODE_WEIGHT)
    );
}
