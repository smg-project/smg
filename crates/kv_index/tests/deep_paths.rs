//! A path of a tree is as deep as the prompts inserted along it nest: each
//! shorter prefix of the one before splits it once more. Purging a tenant,
//! evicting from the token tree and dropping a tree must hold on such a path
//! with a small thread stack. Each
//! case runs again in a child process, since a stack overflow aborts the
//! process instead of failing the case.
#![expect(clippy::expect_used)]

use std::{process::Command, sync::Arc};

use kv_index::{TenantId, TokenTree, Tree};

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
