//! A path of a tree is as deep as the prompts inserted along it nest: each
//! shorter prefix of the one before splits it once more. Purging a tenant,
//! evicting from the token tree, dropping a tree, and the text tree's
//! `snapshot`, restore (`from_snapshot`), `merge` (`merge_tree` /
//! `merge_snapshot`), `pretty_print`, and `Debug` must hold on such a path
//! with a small thread stack. Each case runs again in a child process, since a
//! stack overflow aborts the process instead of failing the case.
#![expect(clippy::expect_used)]

use std::{process::Command, sync::Arc};

use kv_index::{
    snapshot::{SnapshotNode, TreeSnapshot},
    TenantId, TokenTree, Tree,
};

/// The variable that tells a child which case to run.
const CHILD: &str = "KV_INDEX_DEEP_PATHS_CHILD";
/// Nodes on the one path of each tree.
const DEPTH: usize = 3_000;
/// The stack of the thread that purges or drops.
const STACK: usize = 256 * 1024;

fn text_path() -> Tree {
    let tree = Tree::new();
    let text = "a".repeat(DEPTH);
    for len in (1..=DEPTH).rev() {
        tree.insert_text(&text[..len], "w0");
    }
    tree
}

fn token_path() -> TokenTree {
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tokens = vec![7; DEPTH * page];
    for pages in (1..=DEPTH).rev() {
        tree.insert_tokens(&tokens[..pages * page], "w0");
    }
    tree
}

fn on_small_stack(work: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(work)
        .expect("the thread starts")
        .join()
        .expect("the work returns");
}

/// Runs `case` in a child process of this binary and holds that it passed.
fn in_child(case: &str, work: impl FnOnce()) {
    if std::env::var_os(CHILD).is_some() {
        work();
        return;
    }
    let output = Command::new(std::env::current_exe().expect("the path of this binary"))
        .args([case, "--exact", "--test-threads=1"])
        .env(CHILD, case)
        .output()
        .expect("the child runs");
    assert!(
        output.status.success(),
        "{case} failed in its child: {:?}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "{case} did not run in its child"
    );
}

#[test]
fn purge_holds_on_a_deep_text_path() {
    in_child("purge_holds_on_a_deep_text_path", || {
        let tree = Arc::new(text_path());
        let tenant: TenantId = Arc::from("w0");
        assert_eq!(tree.tenant_char_size(&tenant), DEPTH * (1 + 1024));
        let purged = Arc::clone(&tree);
        let gone = tenant.clone();
        on_small_stack(move || purged.remove_tenant_all(&gone));
        assert_eq!(tree.tenant_char_size(&tenant), 0);
    });
}

#[test]
fn purge_holds_on_a_deep_token_path() {
    in_child("purge_holds_on_a_deep_token_path", || {
        let tree = Arc::new(token_path());
        let tenant: TenantId = Arc::from("w0");
        assert_eq!(tree.tenant_token_size(&tenant), DEPTH * tree.page_size());
        let purged = Arc::clone(&tree);
        let gone = tenant.clone();
        on_small_stack(move || purged.remove_tenant_all(&gone));
        assert_eq!(tree.tenant_token_size(&tenant), 0);
    });
}

#[test]
fn drop_holds_on_a_deep_text_path() {
    in_child("drop_holds_on_a_deep_text_path", || {
        let tree = text_path();
        on_small_stack(move || drop(tree));
    });
}

#[test]
fn drop_holds_on_a_deep_token_path() {
    in_child("drop_holds_on_a_deep_token_path", || {
        let tree = token_path();
        on_small_stack(move || drop(tree));
    });
}

#[test]
fn eviction_by_size_holds_on_a_deep_token_path() {
    in_child("eviction_by_size_holds_on_a_deep_token_path", || {
        let tree = Arc::new(token_path());
        assert_eq!(tree.total_token_size(), DEPTH * tree.page_size());
        let evicted = Arc::clone(&tree);
        on_small_stack(move || evicted.evict_tenant_by_size(0));
        assert_eq!(tree.total_token_size(), 0);
    });
}

#[test]
fn eviction_by_tenant_holds_on_a_deep_token_path() {
    in_child("eviction_by_tenant_holds_on_a_deep_token_path", || {
        let tree = Arc::new(token_path());
        let tenant: TenantId = Arc::from("w0");
        assert_eq!(tree.tenant_token_size(&tenant), DEPTH * tree.page_size());
        let evicted = Arc::clone(&tree);
        let gone = tenant.clone();
        on_small_stack(move || evicted.evict_tenant(&gone, 0));
        assert_eq!(tree.tenant_token_size(&tenant), 0);
    });
}

fn chain_snapshot(depth: usize, tenant: &str) -> TreeSnapshot {
    let mut nodes = Vec::with_capacity(depth + 1);
    nodes.push(SnapshotNode {
        edge: String::new(),
        tenants: vec![(tenant.to_string(), 1)],
        child_count: u32::from(depth > 0),
    });
    for i in 0..depth {
        nodes.push(SnapshotNode {
            edge: "a".to_string(),
            tenants: vec![(tenant.to_string(), (i + 2) as u64)],
            child_count: u32::from(i + 1 < depth),
        });
    }
    TreeSnapshot { nodes }
}

#[test]
fn snapshot_and_from_snapshot_hold_on_a_deep_text_path() {
    in_child(
        "snapshot_and_from_snapshot_hold_on_a_deep_text_path",
        || {
            let tree = text_path();
            on_small_stack(move || {
                let snap = tree.snapshot();
                assert_eq!(snap.node_count(), DEPTH + 1);
                let restored = Tree::from_snapshot(&snap);
                assert_eq!(restored.total_char_size(), DEPTH * (1 + 1024));
                assert_eq!(restored.snapshot(), snap);
            });
        },
    );
}

#[test]
fn from_snapshot_skip_and_replace_hold_on_a_deep_text_path() {
    in_child(
        "from_snapshot_skip_and_replace_hold_on_a_deep_text_path",
        || {
            // 6,000 exceeds the 256 KiB overflow depth (~5,348 in release) of recursive skip.
            // A valid sibling follows the malformed chain to prove skip advances the cursor.
            const SKIP_DEPTH: usize = 6_000;
            let mut skip_nodes = Vec::with_capacity(SKIP_DEPTH + 2);
            skip_nodes.push(SnapshotNode {
                edge: String::new(),
                tenants: Vec::new(),
                child_count: 2,
            });
            for i in 0..SKIP_DEPTH {
                skip_nodes.push(SnapshotNode {
                    edge: if i == 0 {
                        String::new()
                    } else {
                        "a".to_string()
                    },
                    tenants: Vec::new(),
                    child_count: u32::from(i + 1 < SKIP_DEPTH),
                });
            }
            skip_nodes.push(SnapshotNode {
                edge: "keep".to_string(),
                tenants: vec![("w0".to_string(), 7)],
                child_count: 0,
            });
            let skip_snap = TreeSnapshot { nodes: skip_nodes };

            // Root with two children under 'a': a DEPTH chain replaced by a leaf.
            let mut replace_nodes = Vec::with_capacity(DEPTH + 2);
            replace_nodes.push(SnapshotNode {
                edge: String::new(),
                tenants: Vec::new(),
                child_count: 2,
            });
            for i in 0..DEPTH {
                replace_nodes.push(SnapshotNode {
                    edge: "a".to_string(),
                    tenants: vec![("w0".to_string(), (i + 1) as u64)],
                    child_count: u32::from(i + 1 < DEPTH),
                });
            }
            replace_nodes.push(SnapshotNode {
                edge: "a".to_string(),
                tenants: vec![("w1".to_string(), 999)],
                child_count: 0,
            });
            let replace_snap = TreeSnapshot {
                nodes: replace_nodes,
            };

            on_small_stack(move || {
                let skipped = Tree::from_snapshot(&skip_snap);
                let survivor: TenantId = Arc::from("w0");
                let skipped_snap = skipped.snapshot();
                assert_eq!(skipped_snap.node_count(), 2);
                assert_eq!(skipped_snap.nodes[1].edge, "keep");
                assert_eq!(skipped.total_char_size(), "keep".len() + 1024);
                assert_eq!(skipped.tenant_char_size(&survivor), "keep".len() + 1024);
                assert_eq!(
                    skipped.get_tenant_char_count(),
                    skipped.get_used_size_per_tenant()
                );

                let replaced = Tree::from_snapshot(&replace_snap);
                assert_eq!(replaced.total_char_size(), 1 + 1024);
                assert_eq!(
                    replaced.get_tenant_char_count(),
                    replaced.get_used_size_per_tenant()
                );
            });
        },
    );
}

#[test]
fn merge_tree_and_merge_snapshot_hold_on_a_deep_text_path() {
    in_child(
        "merge_tree_and_merge_snapshot_hold_on_a_deep_text_path",
        || {
            // Case 1 (exact match), Case 2 (local prefix of remote), Case 3 (remote prefix of local),
            // disjoint graft (clone_subtree_as + accumulate_tenant_counts), and merge_snapshot.
            let local_exact = text_path();
            let remote_exact = text_path();

            let local_case2 = text_path();
            let remote_case2 = Tree::new();
            remote_case2.insert_text(&"a".repeat(DEPTH), "w1");

            let local_case3 = Tree::new();
            local_case3.insert_text(&"a".repeat(DEPTH), "w1");
            let remote_case3 = text_path();

            let local_graft = Tree::new();
            let remote_graft = text_path();

            let local_snap = text_path();
            let remote_snap = chain_snapshot(DEPTH, "w1");

            on_small_stack(move || {
                local_exact.merge_tree(&remote_exact);
                assert_eq!(local_exact.total_char_size(), DEPTH * 1025);

                local_case2.merge_tree(&remote_case2);
                assert_eq!(local_case2.total_char_size(), 2 * DEPTH * 1025);

                local_case3.merge_tree(&remote_case3);
                assert_eq!(local_case3.total_char_size(), 2 * DEPTH * 1025);

                local_graft.merge_tree(&remote_graft);
                assert_eq!(local_graft.total_char_size(), DEPTH * 1025);

                local_snap.merge_snapshot(&remote_snap);
                assert_eq!(local_snap.total_char_size(), 2 * DEPTH * 1025);
            });
        },
    );
}

#[test]
fn pretty_print_and_debug_hold_on_a_deep_text_path() {
    in_child("pretty_print_and_debug_hold_on_a_deep_text_path", || {
        // 1,000 exceeds the 256 KiB overflow depth (~697 in release) of recursive node_to_string.
        let printable = Tree::new();
        let text = "a".repeat(1_000);
        for len in (1..=1_000).rev() {
            printable.insert_text(&text[..len], "w0");
        }
        let deep = text_path();
        on_small_stack(move || {
            printable.pretty_print();
            let dbg = format!("{deep:?}");
            assert!(dbg.contains("Tree"), "unexpected Debug output: {dbg}");
        });
    });
}
