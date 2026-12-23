use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
};

use dashmap::DashMap;

use super::{
    super::{
        intern_tenant, page_key_of, NodeRef, TenantId, TokenId, TokenPageHasherBuilder,
        TokenPageKey, TokenTree, NODE_SHARD_COUNT, PAGE_SIZE, PURGE_COLLECT_VISITS,
        ROOT_SHARD_COUNT,
    },
    make_tokens,
};

const MAX_WAIT_YIELDS: usize = 5_000_000;

struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

fn count_children_shards(map: &DashMap<TokenPageKey, NodeRef, TokenPageHasherBuilder>) -> usize {
    // DashMap picks the shard from the top bits of `hash << 7`, and `TokenPageHasher` keeps a
    // `u64` key as its hash, so `idx` lands in the 10 bits that address up to 1024 shards.
    let shift = usize::BITS - 17;
    let mut held = Vec::new();
    for idx in 0..1024_u64 {
        if let Some(entry) = map.try_entry(idx << shift) {
            held.push(entry);
        }
    }
    held.len()
}

#[test]
fn non_root_nodes_use_compact_shard_counts() {
    assert_eq!(NODE_SHARD_COUNT, 2);
    assert_eq!(ROOT_SHARD_COUNT, 32);

    let tree = TokenTree::new();
    let tokens = make_tokens(1, 1);
    let page_key = page_key_of(&tokens, PAGE_SIZE);
    tree.insert_tokens(&tokens, "w1");

    assert_eq!(count_children_shards(&tree.root.children), ROOT_SHARD_COUNT);

    let child = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()))
        .expect("inserted child");
    assert_eq!(count_children_shards(&child.children), NODE_SHARD_COUNT);

    let mut held_tenant_shards = Vec::new();
    for idx in 0..16 {
        let key = intern_tenant(&format!("token-tree-shard-probe-{idx}"));
        if let Some(entry) = child.tenant_last_access_time.try_entry(key) {
            held_tenant_shards.push(entry);
        }
    }
    assert_eq!(held_tenant_shards.len(), NODE_SHARD_COUNT);
    for idx in 0..64 {
        let probe = format!("token-tree-shard-check-{idx}");
        assert!(
            child
                .tenant_last_access_time
                .try_get(probe.as_str())
                .is_locked(),
            "unexpected unlocked tenant shard on non-root node"
        );
    }
}

#[expect(
    clippy::type_complexity,
    reason = "mirrors TokenTree::entry_by_hash return tuple directly"
)]
fn run_entry_by_hash_across_tokens_lock(
    mutate: impl FnOnce(&TokenTree, &NodeRef),
) -> Option<(Vec<TokenId>, Vec<(TenantId, u64)>)> {
    let tree = TokenTree::new();
    let tokens = make_tokens(100, 1);
    let page_key = page_key_of(&tokens, PAGE_SIZE);
    let hash = 0x1111_u64;
    tree.insert_tokens_with_hash(&tokens, "w1", hash);

    let leaf = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()))
        .expect("inserted leaf");
    assert_eq!(Arc::strong_count(&leaf), 2);

    let aborted = AtomicBool::new(false);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let _abort = AbortOnPanic(&aborted);
        let tokens_guard = leaf.write_lock.write();
        let handle = scope.spawn(|| {
            let _worker_abort = AbortOnPanic(&aborted);
            let entry = tree.entry_by_hash(hash);
            done.store(true, Ordering::Release);
            entry
        });

        // Reaching 4 strong refs proves `path_from_root` cloned `leaf` after the initial
        // epoch/hash checks and tenant snapshot, and is now gated on `tokens_guard`.
        for _ in 0..MAX_WAIT_YIELDS {
            if Arc::strong_count(&leaf) >= 4
                || done.load(Ordering::Acquire)
                || aborted.load(Ordering::Acquire)
            {
                break;
            }
            thread::yield_now();
        }
        let paused = Arc::strong_count(&leaf) >= 4
            && !done.load(Ordering::Acquire)
            && !aborted.load(Ordering::Acquire);
        if paused {
            mutate(&tree, &leaf);
        }
        drop(tokens_guard);

        let entry = handle.join().expect("entry_by_hash thread");
        assert!(
            paused,
            "entry_by_hash did not pause in path_from_root within {MAX_WAIT_YIELDS} yields"
        );
        entry
    })
}

#[test]
fn entry_by_hash_rejects_post_snapshot_rebind_or_clear_epoch_advance() {
    let expected_tokens = make_tokens(100, 1);

    let live = run_entry_by_hash_across_tokens_lock(|_, _| {});
    let (path, tenants) = live.expect("unchanged entry must remain valid");
    assert_eq!(path, expected_tokens);
    assert_eq!(tenants.len(), 1);
    assert_eq!(tenants[0].0.as_ref(), "w1");

    let rebound = run_entry_by_hash_across_tokens_lock(|_, leaf| {
        leaf.path_hash.store(0x2222, Ordering::Relaxed);
    });
    assert!(
        rebound.is_none(),
        "entry_by_hash must reject a node whose path_hash changed after snapshot"
    );

    let cleared = run_entry_by_hash_across_tokens_lock(|tree, _| {
        tree.clear_epoch.fetch_add(1, Ordering::Release);
    });
    assert!(
        cleared.is_none(),
        "entry_by_hash must reject a snapshot taken before clear_epoch advanced"
    );
}

#[test]
fn cleanup_keeps_node_recredited_before_parent_detach() {
    let tree = TokenTree::new();
    let tokens = make_tokens(800, 1);
    let page_key = page_key_of(&tokens, PAGE_SIZE);
    let hash = 0x3333_u64;
    let victim: TenantId = Arc::from("victim");

    tree.insert_tokens_with_hash(&tokens, "victim", hash);
    let leaf = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()))
        .expect("inserted leaf");
    leaf.tenant_last_access_time.clear();

    let root_refs = Arc::strong_count(&tree.root);
    let aborted = AtomicBool::new(false);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let _abort = AbortOnPanic(&aborted);
        let pk_guard = leaf.page_key.write();
        let handle = scope.spawn(|| {
            let _worker_abort = AbortOnPanic(&aborted);
            tree.cleanup_empty_ancestors_with_parent(&leaf, &victim);
            done.store(true, Ordering::Release);
        });

        // Upgrading `leaf.parent` raises `tree.root`'s refcount right before `page_key.read()`.
        for _ in 0..MAX_WAIT_YIELDS {
            if Arc::strong_count(&tree.root) > root_refs
                || done.load(Ordering::Acquire)
                || aborted.load(Ordering::Acquire)
            {
                break;
            }
            thread::yield_now();
        }
        let paused = Arc::strong_count(&tree.root) > root_refs
            && !done.load(Ordering::Acquire)
            && !aborted.load(Ordering::Acquire);
        if paused {
            leaf.touch_tenant(&intern_tenant("survivor"), 1, false);
        }
        drop(pk_guard);

        handle.join().expect("cleanup thread");
        assert!(
            paused,
            "cleanup did not pause on leaf.page_key within {MAX_WAIT_YIELDS} yields"
        );
    });

    let retained = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()));
    assert!(
        retained.is_some_and(|node| Arc::ptr_eq(&node, &leaf)),
        "cleanup detached a node that regained a tenant before remove_if"
    );
    let matched = tree.match_prefix_with_counts(&tokens);
    assert_eq!(matched.matched_token_count, PAGE_SIZE);
    assert_eq!(matched.tenant.as_ref(), "survivor");
    assert!(tree.entry_by_hash(hash).is_some());
}

#[test]
fn remove_tenant_all_skips_unrelated_subtrees_when_pruned_count_matches() {
    let tree = TokenTree::new();
    let target_tokens = make_tokens(1, 1);
    let other_parent_tokens = make_tokens(10_000, 1);
    let other_full_tokens = make_tokens(10_000, 2);

    tree.insert_tokens(&target_tokens, "target");
    tree.insert_tokens(&other_parent_tokens, "other");
    tree.insert_tokens(&other_full_tokens, "other");

    let target: TenantId = Arc::from("target");
    PURGE_COLLECT_VISITS.with(|n| n.set(0));
    tree.remove_tenant_all(&target);
    // Only the pruned pass runs, popping the root and the target leaf.
    assert_eq!(PURGE_COLLECT_VISITS.with(|n| n.get()), 2);

    assert_eq!(tree.tenant_token_size(&target), 0);
    assert!(!tree.get_tenant_token_counts().contains_key("target"));
    assert_eq!(
        tree.match_prefix_with_counts(&other_full_tokens)
            .matched_token_count,
        other_full_tokens.len()
    );
}

#[test]
fn collect_tenant_nodes_returns_only_non_root_nodes_owned_by_tenant() {
    let tree = TokenTree::new();
    let target_prefix = make_tokens(1, 1);
    let target_full = make_tokens(1, 2);
    tree.insert_tokens(&target_prefix, "target");
    tree.insert_tokens(&target_full, "target");

    tree.insert_tokens(&make_tokens(10_000, 1), "other");
    tree.insert_tokens(&make_tokens(10_000, 2), "other");
    tree.insert_tokens(&make_tokens(20_000, 1), "other");

    let parent_pk = page_key_of(&target_prefix, PAGE_SIZE);
    let child_pk = page_key_of(&target_full[PAGE_SIZE..], PAGE_SIZE);
    let parent = tree
        .root
        .children
        .get(&parent_pk)
        .map(|entry| Arc::clone(entry.value()))
        .expect("target parent");
    let child = parent
        .children
        .get(&child_pk)
        .map(|entry| Arc::clone(entry.value()))
        .expect("target child");
    assert!(tree.root.tenant_last_access_time.contains_key("target"));

    let target: TenantId = Arc::from("target");
    let mut nodes = Vec::new();
    TokenTree::collect_tenant_nodes(&tree.root, &target, &mut nodes);
    assert_eq!(nodes.len(), 2);
    assert!(nodes.iter().all(|node| !Arc::ptr_eq(node, &tree.root)));
    assert!(nodes.iter().any(|node| Arc::ptr_eq(node, &parent)));
    assert!(nodes.iter().any(|node| Arc::ptr_eq(node, &child)));

    parent.tenant_last_access_time.remove("target");
    nodes.clear();
    TokenTree::collect_tenant_nodes(&tree.root, &target, &mut nodes);
    assert_eq!(nodes.len(), 1);
    assert!(Arc::ptr_eq(&nodes[0], &child));
    assert!(!Arc::ptr_eq(&nodes[0], &tree.root));
}
