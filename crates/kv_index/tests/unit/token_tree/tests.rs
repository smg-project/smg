use std::{
    cell::RefCell,
    sync::{atomic::AtomicBool, mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use super::*;

impl Node {
    fn buf_slice(&self) -> &[TokenId] {
        match &self.buf {
            TokenBuf::Owned(b, _) => b,
            TokenBuf::Shared(a, _) => a,
        }
    }

    fn tokens_slice(&self) -> &[TokenId] {
        self.slice(None)
    }
}

type TestHook = RefCell<Option<Box<dyn FnMut()>>>;

thread_local! {
    static AFTER_SNAPSHOT_HOOK: TestHook = const { RefCell::new(None) };
    static ON_SNAPSHOT_RETRY_HOOK: TestHook = const { RefCell::new(None) };
    static BEFORE_INSERT_STEP_HOOK: TestHook = const { RefCell::new(None) };
    static BEFORE_CREDIT_HOOK: TestHook = const { RefCell::new(None) };
    static BEFORE_RECORD_HASH_HOOK: TestHook = const { RefCell::new(None) };
    static BEFORE_REPLAY_STEP_HOOK: TestHook = const { RefCell::new(None) };
    static BEFORE_COLLECT_LEAVES_HOOK: TestHook = const { RefCell::new(None) };
    static AFTER_COLLECT_LEAVES_HOOK: TestHook = const { RefCell::new(None) };
    static BEFORE_PURGE_PASS_HOOK: TestHook = const { RefCell::new(None) };
    static BEFORE_EVICT_REMOVE_HOOK: TestHook = const { RefCell::new(None) };
}

fn run_hook(slot: &'static thread::LocalKey<TestHook>) {
    let hook = slot.with(|cell| cell.borrow_mut().take());
    if let Some(mut hook) = hook {
        hook();
        slot.with(|cell| *cell.borrow_mut() = Some(hook));
    }
}

fn with_hook<T>(
    slot: &'static thread::LocalKey<TestHook>,
    hook: impl FnMut() + 'static,
    f: impl FnOnce() -> T,
) -> T {
    struct Reset(&'static thread::LocalKey<TestHook>);
    impl Drop for Reset {
        fn drop(&mut self) {
            self.0.with(|cell| *cell.borrow_mut() = None);
        }
    }
    slot.with(|cell| *cell.borrow_mut() = Some(Box::new(hook)));
    let _reset = Reset(slot);
    f()
}

pub(super) fn after_snapshot_hook() {
    run_hook(&AFTER_SNAPSHOT_HOOK);
}

pub(super) fn on_snapshot_retry_hook() {
    run_hook(&ON_SNAPSHOT_RETRY_HOOK);
}

pub(super) fn before_insert_step_hook() {
    run_hook(&BEFORE_INSERT_STEP_HOOK);
}

pub(super) fn before_credit_hook() {
    run_hook(&BEFORE_CREDIT_HOOK);
}

pub(super) fn before_record_hash_hook() {
    run_hook(&BEFORE_RECORD_HASH_HOOK);
}

pub(super) fn before_replay_step_hook() {
    run_hook(&BEFORE_REPLAY_STEP_HOOK);
}

pub(super) fn before_collect_leaves_hook() {
    run_hook(&BEFORE_COLLECT_LEAVES_HOOK);
}

pub(super) fn after_collect_leaves_hook() {
    run_hook(&AFTER_COLLECT_LEAVES_HOOK);
}

pub(super) fn before_purge_pass_hook() {
    run_hook(&BEFORE_PURGE_PASS_HOOK);
}

pub(super) fn before_evict_remove_hook() {
    run_hook(&BEFORE_EVICT_REMOVE_HOOK);
}

fn with_after_snapshot_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&AFTER_SNAPSHOT_HOOK, hook, f)
}

fn with_on_snapshot_retry_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&ON_SNAPSHOT_RETRY_HOOK, hook, f)
}

fn with_before_insert_step_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&BEFORE_INSERT_STEP_HOOK, hook, f)
}

fn with_before_credit_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&BEFORE_CREDIT_HOOK, hook, f)
}

fn with_before_record_hash_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&BEFORE_RECORD_HASH_HOOK, hook, f)
}

fn with_before_replay_step_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&BEFORE_REPLAY_STEP_HOOK, hook, f)
}

fn with_before_collect_leaves_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&BEFORE_COLLECT_LEAVES_HOOK, hook, f)
}

fn with_after_collect_leaves_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&AFTER_COLLECT_LEAVES_HOOK, hook, f)
}

fn with_before_purge_pass_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&BEFORE_PURGE_PASS_HOOK, hook, f)
}

fn with_before_evict_remove_hook<T>(hook: impl FnMut() + 'static, f: impl FnOnce() -> T) -> T {
    with_hook(&BEFORE_EVICT_REMOVE_HOOK, hook, f)
}

fn on_threads(tree: &TokenTree, num_threads: usize, body: impl Fn(&TokenTree, usize) + Sync) {
    let body = &body;
    thread::scope(|scope| {
        for t in 0..num_threads {
            scope.spawn(move || body(tree, t));
        }
    });
}

fn make_tokens(base: u32, pages: usize) -> Vec<TokenId> {
    (0..(pages * PAGE_SIZE)).map(|i| base + i as u32).collect()
}

fn branching_paths() -> (Vec<TokenId>, Vec<TokenId>, Vec<TokenId>) {
    let branch = |second: u32| {
        let mut tokens = make_tokens(1, 1);
        tokens.extend(make_tokens(second, 1));
        tokens
    };
    (branch(100), branch(200), branch(300))
}

#[test]
fn test_basic_insert_match() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 32);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let first_page = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&first_page);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let mut extended = tokens.clone();
    extended.extend([100, 101, 102, 103, 104]);
    let result = tree.match_prefix_with_counts(&extended);
    assert_eq!(result.matched_token_count, 32);
}

#[test]
fn test_short_sequences_skipped() {
    let tree = TokenTree::new();

    tree.insert_tokens(&[1, 2, 3, 4, 5], "tenant1");

    let counts = tree.get_tenant_token_counts();
    assert!(counts.is_empty() || counts.get("tenant1").copied().unwrap_or(0) == 0);

    let result = tree.match_prefix_with_counts(&[1, 2, 3, 4, 5]);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, 5);
}

#[test]
fn test_multiple_tenants() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 1);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert!(result.tenant.as_ref() == "tenant1" || result.tenant.as_ref() == "tenant2");
}

#[test]
fn test_prefix_split() {
    let tree = TokenTree::new();

    let long_tokens = make_tokens(1, 3);
    tree.insert_tokens(&long_tokens, "tenant1");

    let short_tokens = make_tokens(1, 1);
    tree.insert_tokens(&short_tokens, "tenant2");

    let result = tree.match_prefix_with_counts(&short_tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&long_tokens);
    assert_eq!(result.matched_token_count, 3 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");
}

#[test]
fn test_empty_input() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 1);
    tree.insert_tokens(&tokens, "tenant1");

    let result = tree.match_prefix_with_counts(&[]);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, 0);
}

#[test]
fn test_matched_tenants_all_holders_of_deepest_node() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");
    tree.insert_tokens(&make_tokens(1, 1), "tenant3");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 32);
    let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
    tenants.sort_unstable();
    assert_eq!(tenants, ["tenant1", "tenant2"]);
}

#[test]
fn test_matched_tenants_empty_on_no_match() {
    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(1, 1), "tenant1");

    let result = tree.match_prefix_with_counts(&make_tokens(1000, 1));
    assert_eq!(result.matched_token_count, 0);
    assert!(result.matched_tenants.is_empty());
}

#[test]
fn test_matched_tenants_capped() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 1);
    for i in 0..(MATCHED_TENANTS_CAP + 4) {
        tree.insert_tokens(&tokens, &format!("tenant{i}"));
    }

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.matched_tenants.len(), MATCHED_TENANTS_CAP);
}

#[test]
fn test_match_and_insert_with_populates_matched_tenants() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let result = tree.match_and_insert_with(&tokens, |result| {
        let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
        tenants.sort_unstable();
        assert_eq!(tenants, ["tenant1", "tenant2"]);
        Some("tenant3")
    });
    assert_eq!(result.matched_token_count, 32);

    let result = tree.match_prefix_with_counts(&tokens);
    assert!(result
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == "tenant3"));
}

#[test]
fn test_no_match() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 1);
    tree.insert_tokens(&tokens, "tenant1");

    let other = make_tokens(1000, 1);
    let result = tree.match_prefix_with_counts(&other);
    assert_eq!(result.matched_token_count, 0);
}

#[test]
fn test_eviction() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1, 3);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");

    let counts = tree.get_tenant_token_counts();
    assert!(counts.get("tenant1").unwrap() > &0);

    tree.evict(&TenantId::from("tenant1"), 0);

    let new_counts = tree.get_tenant_token_counts();
    let new_count = new_counts.get("tenant1").copied().unwrap_or(0);
    assert!(new_count < *counts.get("tenant1").unwrap());
}

#[test]
fn test_concurrent_insert_match() {
    let tree = Arc::new(TokenTree::new());
    let mut handles = vec![];

    for i in 0..4 {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for j in 0..100 {
                let base = (i * 1000000 + j * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("tenant{i}"));
            }
        }));
    }

    for i in 0..4 {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for j in 0..100 {
                let base = (i * 1000000 + j * 1000) as u32;
                let tokens = make_tokens(base, 2);
                let _ = tree.match_prefix_with_counts(&tokens);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_prefix_match_with_counts() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 2 * PAGE_SIZE);

    let first_page = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&first_page);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.input_token_count, PAGE_SIZE);

    let extended = make_tokens(1, 3);
    let result = tree.match_prefix_with_counts(&extended);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 3 * PAGE_SIZE);
}

#[test]
fn test_disjoint_paths() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 1);
    let tokens2 = make_tokens(1000, 1);
    let tokens3 = make_tokens(2000, 1);

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");
    tree.insert_tokens(&tokens3, "tenant3");

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");

    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant3");
}

#[test]
fn test_branching_paths() {
    let tree = TokenTree::new();

    let (tokens1, tokens2, tokens3) = branching_paths();

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");
    tree.insert_tokens(&tokens3, "tenant3");

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");

    let first_page = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&first_page);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
}

#[test]
fn test_radix_tree_trait() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    RadixTree::insert(&tree, &tokens, "tenant1");

    let tenant = RadixTree::prefix_match(&tree, &tokens);
    assert!(tenant.is_some());
    assert_eq!(tenant.unwrap().as_ref(), "tenant1");

    let extended = make_tokens(1, 3);
    let result = RadixTree::prefix_match_with_counts(&tree, &extended);
    assert_eq!(result.matched_count(), 2 * PAGE_SIZE);
    assert_eq!(result.input_count(), 3 * PAGE_SIZE);

    assert!(RadixTree::tenant_size(&tree, &TenantId::from("tenant1")) > 0);
}

#[test]
fn test_clear() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 1);
    let tokens2 = make_tokens(1000, 1);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");

    assert!(!tree.get_tenant_token_counts().is_empty());

    tree.clear();

    assert!(tree.get_tenant_token_counts().is_empty());
    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(result.matched_token_count, 0);
}

#[test]
fn test_tenant_token_count() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1, 3);
    let tokens3 = make_tokens(1000, 1);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");
    tree.insert_tokens(&tokens3, "tenant2");

    let tenant1_id: TenantId = Arc::from("tenant1");
    let tenant2_id: TenantId = Arc::from("tenant2");

    assert!(tree.tenant_token_size(&tenant1_id) >= PAGE_SIZE);
    assert!(tree.tenant_token_size(&tenant2_id) >= PAGE_SIZE);

    let counts = tree.get_tenant_token_counts();
    assert!(counts.contains_key("tenant1"));
    assert!(counts.contains_key("tenant2"));
}

#[test]
fn test_cold_start() {
    let tree = TokenTree::new();
    let result = tree.match_prefix_with_counts(&[1, 2, 3, 4, 5]);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, 5);

    let tokens = make_tokens(1, 1);
    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 0);
    assert_eq!(result.input_token_count, PAGE_SIZE);
}

#[test]
fn test_exact_match_seq() {
    let tree = TokenTree::new();

    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, &format!("tenant{i}"));
    }

    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        let result = tree.match_prefix_with_counts(&tokens);
        assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(result.tenant.as_ref(), &format!("tenant{i}"));
    }
}

#[test]
fn test_exact_match_concurrent() {
    let tree = TokenTree::new();
    let num_threads = 8;
    let entries_per_thread = 100;

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            let result = tree.match_prefix_with_counts(&tokens);
            assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
            assert_eq!(result.tenant.as_ref(), &format!("tenant{t}"));
        }
    });
}

#[test]
fn test_partial_match_concurrent() {
    let tree = TokenTree::new();
    let num_threads = 8;
    let entries_per_thread = 100;

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 3);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..entries_per_thread {
            let base = (t * 1000000 + i * 1000) as u32;
            let partial = make_tokens(base, 1);
            let result = tree.match_prefix_with_counts(&partial);
            assert_eq!(result.matched_token_count, PAGE_SIZE);
        }
    });
}

#[test]
fn test_group_prefix_insert_match_concurrent() {
    let tree = TokenTree::new();
    let num_threads = 8;

    let common_prefix = make_tokens(100, 1);

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..50 {
            let mut tokens = common_prefix.clone();
            let suffix = make_tokens((t * 10000 + i * 100) as u32, 1);
            tokens.extend(suffix);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    let result = tree.match_prefix_with_counts(&common_prefix);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
}

#[test]
fn test_mixed_concurrent_insert_match() {
    let tree = Arc::new(TokenTree::new());
    let num_threads = 4;

    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, &format!("initial{i}"));
    }

    let mut handles = vec![];

    for t in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for i in 0..100 {
                let base = (10000000 + t * 100000 + i * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("new_tenant{t}"));
            }
        }));
    }

    for t in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for _ in 0..100 {
                let base = ((t * 10) * 1000) as u32;
                let tokens = make_tokens(base, 2);
                let result = tree.match_prefix_with_counts(&tokens);
                assert!(result.matched_token_count > 0);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_simple_eviction() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1000, 2);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_advanced_eviction() {
    let tree = TokenTree::new();

    let (tokens1, tokens2, tokens3) = branching_paths();

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");
    tree.insert_tokens(&tokens3, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");

    let initial_size = tree.tenant_token_size(&tenant1_id);
    tree.evict_tenant(&tenant1_id, initial_size / 2);
    let after_size = tree.tenant_token_size(&tenant1_id);

    assert!(after_size <= initial_size);
}

#[test]
fn test_concurrent_operations_with_eviction() {
    let tree = Arc::new(TokenTree::new());
    let num_threads = 4;

    for i in 0..100 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, &format!("tenant{}", i % 4));
    }

    let mut handles = vec![];

    for t in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for i in 0..50 {
                let base = (10000000 + t * 100000 + i * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("tenant{t}"));
            }
        }));
    }

    for t in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            let tenant_id: TenantId = Arc::from(format!("tenant{t}"));
            for _ in 0..10 {
                tree.evict_tenant(&tenant_id, 50);
                thread::sleep(Duration::from_millis(1));
            }
        }));
    }

    for _ in 0..num_threads {
        let tree = Arc::clone(&tree);
        handles.push(thread::spawn(move || {
            for i in 0..50 {
                let base = (i * 1000) as u32;
                let tokens = make_tokens(base, 1);
                let _ = tree.match_prefix_with_counts(&tokens);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let sum: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum);
}

#[test]
fn test_get_used_size_per_tenant() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1, 3);
    let tokens3 = make_tokens(1000, 1);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");
    tree.insert_tokens(&tokens3, "tenant2");

    let counts = tree.get_tenant_token_counts();

    assert_eq!(*counts.get("tenant1").unwrap(), 3 * PAGE_SIZE);
    assert_eq!(*counts.get("tenant2").unwrap(), PAGE_SIZE);
}

#[test]
fn repeat_insert_does_not_inflate_tenant_count() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 3);

    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant1");

    let counts = tree.get_tenant_token_counts();
    assert_eq!(*counts.get("tenant1").unwrap(), 3 * PAGE_SIZE);
}

#[test]
fn match_and_insert_with_repeat_keeps_count_stable() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 3);

    for _ in 0..3 {
        tree.match_and_insert_with(&tokens, |_| Some("tenant1"));
    }

    let counts = tree.get_tenant_token_counts();
    assert_eq!(*counts.get("tenant1").unwrap(), 3 * PAGE_SIZE);
}

#[test]
fn match_and_insert_repeat_keeps_count_stable() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 3);

    tree.match_and_insert(&tokens, "tenant1");
    tree.match_and_insert(&tokens, "tenant1");
    tree.match_and_insert(&tokens, "tenant1");

    let counts = tree.get_tenant_token_counts();
    assert_eq!(*counts.get("tenant1").unwrap(), 3 * PAGE_SIZE);
}

#[test]
fn test_prefix_match_tenant() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert!(result.tenant.as_ref() == "tenant1" || result.tenant.as_ref() == "tenant2");
}

#[test]
fn test_complex_tenant_eviction() {
    let tree = TokenTree::new();

    let (tokens1, tokens2, tokens3) = branching_paths();

    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");
    tree.insert_tokens(&tokens3, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_empty_node_cleanup_after_eviction() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(500, 2); // Unique path
    tree.insert_tokens(&tokens1, "tenant1");

    assert!(
        !tree.root.children.is_empty(),
        "Tree should have children after insert"
    );

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    assert!(
        tree.root.children.is_empty(),
        "Empty nodes should be removed after tenant eviction"
    );

    assert_eq!(tree.tenant_token_size(&tenant1_id), 0);
}

#[test]
fn test_partial_cleanup_shared_nodes() {
    let tree = TokenTree::new();

    let tokens = make_tokens(100, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    assert!(
        !tree.root.children.is_empty(),
        "Shared nodes should NOT be removed when other tenants exist"
    );

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_leaf_first_eviction() {
    let tree = TokenTree::new();

    let path_abc = make_tokens(1, 3); // 3 pages
    tree.insert_tokens(&path_abc, "tenant1");

    let path_a = make_tokens(1, 1); // 1 page
    tree.insert_tokens(&path_a, "tenant1");

    let initial_count = tree.tenant_token_size(&Arc::from("tenant1"));
    assert_eq!(initial_count, 3 * PAGE_SIZE);

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&path_abc);
    assert!(
        result.matched_token_count <= 2 * PAGE_SIZE,
        "Expected at most 2 pages matched after evicting leaf, got {}",
        result.matched_token_count / PAGE_SIZE
    );

    let result = tree.match_prefix_with_counts(&path_a);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "Shared prefix A should still be cached"
    );

    tree.evict_tenant(&tenant1_id, PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&path_abc);
    assert!(
        result.matched_token_count <= PAGE_SIZE,
        "Expected at most 1 page matched after evicting B"
    );

    let result = tree.match_prefix_with_counts(&path_a);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "Root prefix A should survive longest"
    );
}

#[test]
fn a_tie_of_stamps_evicts_the_leaf_a_walk_reaches_first() {
    let tree = TokenTree::with_policy(EvictionPolicy::Lru);
    let tenant: TenantId = Arc::from("tenant1");
    tree.insert_tokens(&make_tokens(1, 1), "tenant1");
    tree.insert_tokens(&make_tokens(1000, 1), "tenant1");
    let leaves: Vec<NodeRef> = tree
        .root
        .children
        .iter()
        .map(|child| Arc::clone(child.value()))
        .collect();
    assert_eq!(leaves.len(), 2, "two leaves under the root");
    for leaf in &leaves {
        leaf.tenant_last_access_time
            .insert(intern_tenant("tenant1"), 7);
    }

    tree.evict_tenant(&tenant, PAGE_SIZE);

    let kept: Vec<bool> = leaves
        .iter()
        .map(|leaf| leaf.tenant_last_access_time.contains_key("tenant1"))
        .collect();
    assert_eq!(
        kept,
        [false, true],
        "the first leaf in map order goes first"
    );
}

#[test]
fn test_existing_is_prefix_of_new() {
    let tree = TokenTree::new();

    let short_tokens = make_tokens(1, 1);
    tree.insert_tokens(&short_tokens, "tenant1");

    let long_tokens = make_tokens(1, 3);
    tree.insert_tokens(&long_tokens, "tenant2");

    let result = tree.match_prefix_with_counts(&short_tokens);
    assert_eq!(result.matched_token_count, PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&long_tokens);
    assert_eq!(result.matched_token_count, 3 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant2");
}

#[test]
fn test_prefix_match_with_counts_accuracy() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 4);
    tree.insert_tokens(&tokens, "tenant1");

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 4 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 4 * PAGE_SIZE);

    let partial = make_tokens(1, 2);
    let result = tree.match_prefix_with_counts(&partial);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 2 * PAGE_SIZE);

    let extended = make_tokens(1, 6);
    let result = tree.match_prefix_with_counts(&extended);
    assert_eq!(result.matched_token_count, 4 * PAGE_SIZE);
    assert_eq!(result.input_token_count, 6 * PAGE_SIZE);
}

#[test]
fn test_multiple_splits_same_path() {
    let tree = TokenTree::new();

    let tokens4 = make_tokens(1, 4);
    tree.insert_tokens(&tokens4, "tenant1");

    let tokens3 = make_tokens(1, 3);
    tree.insert_tokens(&tokens3, "tenant2");

    let tokens2 = make_tokens(1, 2);
    tree.insert_tokens(&tokens2, "tenant3");

    let tokens1 = make_tokens(1, 1);
    tree.insert_tokens(&tokens1, "tenant4");

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(result.matched_token_count, PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(result.matched_token_count, 3 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens4);
    assert_eq!(result.matched_token_count, 4 * PAGE_SIZE);
}

#[test]
fn test_high_contention_same_prefix() {
    let tree = TokenTree::new();
    let prefix = make_tokens(100, 1);
    let num_threads = 16;

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..100 {
            let mut tokens = prefix.clone();
            let suffix = make_tokens((t * 10000 + i * 100) as u32, 1);
            tokens.extend(suffix);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    let result = tree.match_prefix_with_counts(&prefix);
    assert_eq!(result.matched_token_count, PAGE_SIZE);
}

#[test]
fn test_rapid_insert_remove_cycles() {
    let tree = TokenTree::new();
    let num_threads = 4;

    on_threads(&tree, num_threads, |tree, t| {
        let tenant_id: TenantId = Arc::from(format!("tenant{t}"));
        for cycle in 0..10 {
            for i in 0..20 {
                let base = (t * 10000000 + cycle * 100000 + i * 1000) as u32;
                let tokens = make_tokens(base, 2);
                tree.insert_tokens(&tokens, &format!("tenant{t}"));
            }
            tree.evict_tenant(&tenant_id, 10);
        }
    });
}

#[test]
fn test_eviction_empty_tree() {
    let tree = TokenTree::new();
    let tenant_id: TenantId = Arc::from("nonexistent");

    tree.evict_tenant(&tenant_id, 0);
    tree.evict_tenant(&tenant_id, 100);
}

#[test]
fn test_eviction_zero_max_size() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 2);
    let tokens2 = make_tokens(1000, 2);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");

    let tenant_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant_id, 0);

    let size = tree.tenant_token_size(&tenant_id);
    assert!(size < 4 * PAGE_SIZE);
}

#[test]
fn test_eviction_single_tenant_all_entries() {
    let tree = TokenTree::new();

    for i in 0..10 {
        let base = (i * 1000) as u32;
        let tokens = make_tokens(base, 2);
        tree.insert_tokens(&tokens, "tenant1");
    }

    let tenant_id: TenantId = Arc::from("tenant1");
    let initial_size = tree.tenant_token_size(&tenant_id);
    assert!(initial_size > 0);

    tree.evict_tenant(&tenant_id, 0);

    let final_size = tree.tenant_token_size(&tenant_id);
    assert!(final_size < initial_size);
}

#[test]
fn test_last_tenant_cache_update() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 1);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let result1 = tree.match_prefix_with_counts(&tokens);
    let first_tenant = result1.tenant.clone();

    let result2 = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result2.tenant, first_tenant);
}

#[test]
fn test_stale_cache_after_tenant_removal() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "tenant1");
    tree.insert_tokens(&tokens, "tenant2");

    let _ = tree.match_prefix_with_counts(&tokens);

    let tenant1_id: TenantId = Arc::from("tenant1");
    tree.evict_tenant(&tenant1_id, 0);

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
}

#[test]
fn test_token_count_consistency_after_operations() {
    let tree = TokenTree::new();

    let tokens1 = make_tokens(1, 3);
    let tokens2 = make_tokens(1, 5);
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant1");

    let tenant1_id: TenantId = Arc::from("tenant1");
    let count1 = tree.tenant_token_size(&tenant1_id);
    assert!(count1 >= PAGE_SIZE);

    tree.evict_tenant(&tenant1_id, count1 / 2);
    let count2 = tree.tenant_token_size(&tenant1_id);
    assert!(count2 <= count1);

    let tokens3 = make_tokens(2000, 2);
    tree.insert_tokens(&tokens3, "tenant1");
    let count3 = tree.tenant_token_size(&tenant1_id);
    assert!(count3 >= count2);
}

#[test]
fn test_tree_structure_integrity_after_stress() {
    let tree = TokenTree::new();
    let num_threads = 8;

    on_threads(&tree, num_threads, |tree, t| {
        for i in 0..200 {
            let base = (t * 10000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            tree.insert_tokens(&tokens, &format!("tenant{t}"));
        }
    });

    for t in 0..num_threads {
        for i in 0..10 {
            let base = (t * 10000000 + i * 1000) as u32;
            let tokens = make_tokens(base, 2);
            let result = tree.match_prefix_with_counts(&tokens);
            assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
        }
    }
}

#[test]
fn test_very_long_sequences() {
    let tree = TokenTree::new();

    let long_seq = make_tokens(1, 64);
    tree.insert_tokens(&long_seq, "tenant1");

    let result = tree.match_prefix_with_counts(&long_seq);
    assert_eq!(result.matched_token_count, 64 * PAGE_SIZE);
    assert_eq!(result.tenant.as_ref(), "tenant1");

    let prefix = make_tokens(1, 32);
    let result = tree.match_prefix_with_counts(&prefix);
    assert_eq!(result.matched_token_count, 32 * PAGE_SIZE);
}

#[test]
fn test_many_tenants_same_path() {
    let tree = TokenTree::new();

    let tokens = make_tokens(1, 2);

    for i in 0..100 {
        tree.insert_tokens(&tokens, &format!("tenant{i}"));
    }

    let result = tree.match_prefix_with_counts(&tokens);
    assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);

    let counts = tree.get_tenant_token_counts();
    assert!(!counts.is_empty()); // At least some tenants tracked
}

#[test]
fn test_token_id_edge_values() {
    let tree = TokenTree::new();

    let mut zeros_page: Vec<TokenId> = (0..PAGE_SIZE as u32).collect();
    zeros_page[0] = 0;
    tree.insert_tokens(&zeros_page, "tenant1");

    let mut max_page: Vec<TokenId> = (0..PAGE_SIZE as u32).collect();
    max_page[0] = u32::MAX;
    tree.insert_tokens(&max_page, "tenant2");

    let mut mixed_page: Vec<TokenId> = (0..PAGE_SIZE as u32).collect();
    mixed_page[0] = 0;
    mixed_page[1] = u32::MAX;
    tree.insert_tokens(&mixed_page, "tenant3");

    let (matched, tenant) = tree.prefix_match_legacy(&zeros_page);
    assert_eq!(matched.len(), PAGE_SIZE);
    assert!(tenant == "tenant1" || tenant == "tenant3");

    let (matched, tenant) = tree.prefix_match_legacy(&max_page);
    assert_eq!(matched.len(), PAGE_SIZE);
    assert_eq!(tenant, "tenant2");
}

#[test]
fn test_hit_ratio_calculation() {
    use crate::MatchResult;

    let tree = TokenTree::new();
    let one_page = make_tokens(1, 1); // 1 page = PAGE_SIZE tokens
    tree.insert_tokens(&one_page, "tenant1");

    let result = tree.match_prefix_with_counts(&one_page);
    assert!((result.hit_ratio() - 1.0).abs() < 0.001);

    let two_pages = make_tokens(1, 2);
    let result = tree.match_prefix_with_counts(&two_pages);
    assert!((result.hit_ratio() - 0.5).abs() < 0.001);

    let no_match = make_tokens(1000, 1);
    let result = tree.match_prefix_with_counts(&no_match);
    assert_eq!(result.hit_ratio(), 0.0);
}

#[test]
fn test_reset_via_trait() {
    use crate::RadixTree;

    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(1, 1), "tenant1");
    tree.insert_tokens(&make_tokens(100, 1), "tenant2");

    assert!(!tree.get_tenant_token_counts().is_empty());

    RadixTree::reset(&tree);

    assert!(tree.get_tenant_token_counts().is_empty());
}

fn three_inserted_pages(tree: &TokenTree) -> [Vec<TokenId>; 3] {
    let pages = [make_tokens(1, 1), make_tokens(100, 1), make_tokens(200, 1)];
    for tokens in &pages {
        tree.insert_tokens(tokens, "tenant1");
    }
    pages
}

#[test]
fn test_eviction_policy_lru() {
    let tree = TokenTree::with_policy(EvictionPolicy::Lru);

    let [tokens1, tokens2, tokens3] = three_inserted_pages(&tree);

    let _ = tree.match_prefix_with_counts(&tokens2);

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens1 should be evicted (oldest)"
    );

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens2 should remain"
    );

    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens3 should remain"
    );
}

#[test]
fn test_eviction_policy_mru() {
    let tree = TokenTree::with_policy(EvictionPolicy::Mru);

    let [tokens1, _, tokens3] = three_inserted_pages(&tree);

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens3 should be evicted (newest)"
    );

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens1 should remain"
    );
}

#[test]
fn test_eviction_policy_fifo() {
    let tree = TokenTree::with_policy(EvictionPolicy::Fifo);

    let [tokens1, _, _] = three_inserted_pages(&tree);

    for _ in 0..10 {
        let _ = tree.match_prefix_with_counts(&tokens1);
    }

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens1 should be evicted (oldest creation)"
    );
}

#[test]
fn test_eviction_policy_filo() {
    let tree = TokenTree::with_policy(EvictionPolicy::Filo);

    let [tokens1, _, tokens3] = three_inserted_pages(&tree);

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens3);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens3 should be evicted (newest creation)"
    );

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens1 should remain"
    );
}

#[test]
fn test_eviction_policy_lfu() {
    let tree = TokenTree::with_policy(EvictionPolicy::Lfu);

    let [tokens1, tokens2, tokens3] = three_inserted_pages(&tree);

    for _ in 0..20 {
        let _ = tree.match_prefix_with_counts(&tokens1);
    }

    for _ in 0..5 {
        let _ = tree.match_prefix_with_counts(&tokens3);
    }

    tree.evict_tenant(&Arc::from("tenant1"), 2 * PAGE_SIZE);

    let result = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(
        result.matched_token_count, 0,
        "tokens2 should be evicted (lowest hit count)"
    );

    let result = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(
        result.matched_token_count, PAGE_SIZE,
        "tokens1 should remain (high hit count)"
    );
}

#[test]
fn test_eviction_policy_enum_default() {
    assert_eq!(EvictionPolicy::default(), EvictionPolicy::Lru);
}

#[test]
fn test_tree_with_policy_getter() {
    let tree_lru = TokenTree::with_policy(EvictionPolicy::Lru);
    assert_eq!(tree_lru.eviction_policy(), EvictionPolicy::Lru);

    let tree_lfu = TokenTree::with_policy(EvictionPolicy::Lfu);
    assert_eq!(tree_lfu.eviction_policy(), EvictionPolicy::Lfu);

    let tree_fifo = TokenTree::with_policy(EvictionPolicy::Fifo);
    assert_eq!(tree_fifo.eviction_policy(), EvictionPolicy::Fifo);
}

#[test]
fn test_tree_with_config() {
    let tree = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    assert_eq!(tree.page_size(), PAGE_SIZE);
    assert_eq!(tree.eviction_policy(), EvictionPolicy::Lfu);

    let tree_default = TokenTree::new();
    assert_eq!(tree_default.page_size(), 16);
    assert_eq!(tree_default.eviction_policy(), EvictionPolicy::Lru);

    let tree_policy = TokenTree::with_policy(EvictionPolicy::Fifo);
    assert_eq!(tree_policy.page_size(), PAGE_SIZE);
    assert_eq!(tree_policy.eviction_policy(), EvictionPolicy::Fifo);
}

#[test]
#[should_panic(expected = "page_size must be at least 1")]
fn test_tree_with_config_invalid_page_size() {
    let _tree = TokenTree::with_config(0, EvictionPolicy::Lru);
}

#[test]
fn test_iter_entries_empty_tree() {
    let tree = TokenTree::new();
    let entries: Vec<_> = tree.iter_entries().collect();
    assert!(entries.is_empty());
}

#[test]
fn test_iter_entries_single_insert() {
    let tree = TokenTree::new();
    let tokens: Vec<TokenId> = (0..16).collect();
    tree.insert_tokens(&tokens, "worker-1");

    let entries: Vec<(Vec<TokenId>, Vec<String>)> = tree
        .iter_entries()
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    let leaf = entries
        .iter()
        .find(|(p, _)| p == &tokens)
        .expect("leaf with the inserted tokens");
    assert_eq!(leaf.1, vec!["worker-1".to_string()]);
}

#[test]
fn test_iter_entries_pre_order_lex_sorted() {
    let tree = TokenTree::new();
    let prefix: Vec<TokenId> = (0..16).collect();
    let mut a: Vec<TokenId> = prefix.clone();
    a.extend(0..16); // child page = [0..16]
    let mut b: Vec<TokenId> = prefix.clone();
    b.extend(100..116); // child page = [100..116]
    tree.insert_tokens(&a, "wa");
    tree.insert_tokens(&b, "wb");

    let paths: Vec<Vec<TokenId>> = tree.iter_entries().map(|(p, _)| p).collect();
    assert!(paths.contains(&a));
    assert!(paths.contains(&b));
    let pos_a = paths.iter().position(|p| p == &a).unwrap();
    let pos_b = paths.iter().position(|p| p == &b).unwrap();
    assert!(pos_a < pos_b, "page-key 0..16 < 100..116");
}

#[test]
fn test_iter_entries_reconstructs_full_token_path_after_mid_walk_split() {
    let tree = TokenTree::new();
    let prefix_a: Vec<TokenId> = (0..16).collect();
    let mut prefix_b: Vec<TokenId> = (100..116).collect();
    prefix_b.extend(200..216);
    tree.insert_tokens(&prefix_a, "w0");
    tree.insert_tokens(&prefix_b, "w1");

    let mut iter = tree.iter_entries();
    let mut seen_a = false;
    for (p, _) in iter.by_ref() {
        if p == prefix_a {
            seen_a = true;
            break;
        }
    }
    assert!(seen_a, "must reach prefix_a before splitting prefix_b");

    let mut split_sibling: Vec<TokenId> = (100..116).collect();
    split_sibling.extend(300..316);
    tree.insert_tokens(&split_sibling, "w2");

    let remaining: Vec<(Vec<TokenId>, Vec<String>)> = iter
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    let suffix_only: Vec<TokenId> = (200..216).collect();
    assert!(
        remaining
            .iter()
            .any(|(p, ts)| p == &prefix_b && ts == &["w1"]),
        "resumed token walk must emit complete prefix_b after split, got: {remaining:?}"
    );
    assert!(
        !remaining.iter().any(|(p, _)| p == &suffix_only),
        "resumed token walk must never emit contracted suffix alone, got: {remaining:?}"
    );
}

#[test]
fn iter_entries_truncates_shared_tokens_across_splits_and_deep_chains() {
    let tree = TokenTree::new();
    let p_prefix = make_tokens(10, 3);
    let mut leaves: Vec<Vec<TokenId>> = (300u32..320)
        .step_by(20)
        .chain([500u32, 600, 700])
        .map(|b| make_tokens(b, 2))
        .collect();
    leaves.sort_by_key(|t| page_key_of(t, PAGE_SIZE));
    let mut p_c = p_prefix.clone();
    p_c.extend_from_slice(&leaves[0][..PAGE_SIZE]);
    let mut p_d = p_prefix.clone();
    p_d.extend_from_slice(&leaves[1]);
    let mut p_d_split = p_prefix.clone();
    p_d_split.extend_from_slice(&leaves[1][..PAGE_SIZE]);

    let sub_key = page_key_of(&p_prefix[PAGE_SIZE..], PAGE_SIZE);
    let later_leaf = (900u32..)
        .map(|b| make_tokens(b, 1))
        .find(|t| page_key_of(t, PAGE_SIZE) > sub_key)
        .expect("find later TokenPageKey");
    let mut p_z = make_tokens(10, 1);
    p_z.extend_from_slice(&later_leaf);

    tree.insert_tokens(&p_prefix, "w0");
    tree.insert_tokens(&p_c, "w1");
    tree.insert_tokens(&p_d, "w2");
    tree.insert_tokens(&p_z, "w3");

    let mut iter = tree.iter_entries();
    let mut saw_c = false;
    for (tokens, _) in iter.by_ref() {
        if tokens == p_c {
            saw_c = true;
            break;
        }
    }
    assert!(saw_c, "iterator must visit p_c before pausing");

    tree.insert_tokens(&make_tokens(10, 2), "w4");
    tree.insert_tokens(&p_d_split, "w5");

    let remaining: Vec<Vec<TokenId>> = iter.map(|(t, _)| t).collect();
    assert!(
        remaining.iter().any(|t| t == &p_d),
        "resumed walk must rebuild full p_d after split, got: {remaining:?}"
    );
    assert!(
        remaining.iter().any(|t| t == &p_z),
        "resumed walk must truncate tokens before sibling p_z, got: {remaining:?}"
    );
    assert!(
        !remaining.iter().any(|t| t == &later_leaf),
        "resumed walk must never emit contracted sibling suffix alone, got: {remaining:?}"
    );

    let deep = TokenTree::new();
    let depth = 120;
    let full = make_tokens(1, depth);
    for pages in (1..=depth).rev() {
        deep.insert_tokens(&full[..pages * PAGE_SIZE], "w0");
    }
    let mut deep_iter = deep.iter_entries();
    let mut count = 0;
    for (tokens, _) in deep_iter.by_ref() {
        count += 1;
        if tokens.len() == full.len() {
            break;
        }
    }
    assert_eq!(count, depth + 1, "expected root plus {depth} depth nodes");
    assert_eq!(deep_iter.stack.len(), depth);
    assert_eq!(deep_iter.path.len(), full.len());
    assert!(
        size_of::<EntryFrame>() <= size_of::<(NodeRef, usize, std::vec::IntoIter<NodeRef>)>(),
        "EntryFrame must store only a prefix length, not an owned Vec"
    );
}

#[test]
fn iter_entries_skips_detached_and_replaced_queued_children() {
    let tree = TokenTree::new();
    let prefix = make_tokens(1, 1);
    let mut suffixes = [make_tokens(100, 1), make_tokens(200, 1)];
    suffixes.sort_by_key(|s| page_key_of(s, PAGE_SIZE));
    let mut left = prefix.clone();
    left.extend_from_slice(&suffixes[0]);
    let mut right = prefix.clone();
    right.extend_from_slice(&suffixes[1]);
    tree.insert_tokens(&left, "w0");
    tree.insert_tokens(&right, "w1");

    let mut iter = tree.iter_entries();
    let mut saw_left = false;
    for (tokens, _) in iter.by_ref() {
        if tokens == left {
            saw_left = true;
            break;
        }
    }
    assert!(saw_left, "iterator must reach `left` first");
    assert!(
        iter.stack
            .last()
            .is_some_and(|frame| frame.remaining_children.len() == 1),
        "`right` must still be queued on the paused parent frame"
    );

    let prefix_key = page_key_of(&prefix, PAGE_SIZE);
    let right_key = page_key_of(&suffixes[1], PAGE_SIZE);
    let prefix_node = Arc::clone(tree.root.children.get(&prefix_key).unwrap().value());
    let replacement = Arc::new(Node::new(&suffixes[1], PAGE_SIZE));
    replacement.set_parent(&prefix_node, right_key);
    replacement.touch_tenant(&intern_tenant("w2"), 2, false);
    prefix_node.children.insert(right_key, replacement);

    let remaining: Vec<Vec<TokenId>> = iter.map(|(t, _)| t).collect();
    assert!(
        remaining.is_empty(),
        "iterator must skip detached/replaced queued child `right`, got: {remaining:?}"
    );
}

#[test]
fn iter_entries_releases_root_when_exhausted_while_active_iter_outlives_tree() {
    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(1, 1), "w0");

    let root_weak = Arc::downgrade(&tree.root);
    let mut active = tree.iter_entries();
    assert!(active.next().is_some());

    let mut exhausted = tree.iter_entries();
    while exhausted.next().is_some() {}
    assert!(exhausted.root.is_none());
    assert!(exhausted.stack.is_empty());

    drop(tree);
    assert!(root_weak.upgrade().is_some());

    drop(active);
    assert!(root_weak.upgrade().is_none());
}

#[test]
fn entries_iter_skips_subtrees_detached_by_clear() {
    let tree = TokenTree::new();
    let alpha = make_tokens(1, 1);
    let beta = make_tokens(100, 1);
    tree.insert_tokens(&alpha, "w1");
    tree.insert_tokens(&beta, "w1");

    let mut iter = tree.iter_entries();
    assert_eq!(iter.next().expect("root").0, Vec::<TokenId>::new());
    assert_eq!(iter.next().expect("alpha").0, alpha);

    tree.clear();
    assert!(
        iter.next().is_none(),
        "paused iterator must skip children detached by clear()"
    );

    let mut deep_leaves = [make_tokens(500, 1), make_tokens(600, 1)];
    deep_leaves.sort_by_key(|s| page_key_of(s, PAGE_SIZE));
    let mut deep_a = make_tokens(1, 2);
    deep_a.extend_from_slice(&deep_leaves[0]);
    let mut deep_b = make_tokens(1, 2);
    deep_b.extend_from_slice(&deep_leaves[1]);
    let mut deep_other = make_tokens(1, 1);
    deep_other.extend(make_tokens(900, 1));
    tree.insert_tokens(&deep_a, "w1");
    tree.insert_tokens(&deep_b, "w1");
    tree.insert_tokens(&deep_other, "w1");

    let mut deep_iter = tree.iter_entries();
    let mut saw_deep_a = false;
    for (tokens, _) in deep_iter.by_ref() {
        if tokens == deep_a {
            saw_deep_a = true;
            break;
        }
    }
    assert!(saw_deep_a);
    assert!(
        deep_iter
            .stack
            .last()
            .is_some_and(|frame| frame.remaining_children.len() == 1),
        "`deep_b` must still be queued on the deep interior frame before clear()"
    );
    tree.clear();
    assert!(
        deep_iter.next().is_none(),
        "paused deep iterator must skip descendants detached by clear()"
    );
}

#[test]
fn clear_advances_epoch_after_wiping_root_so_concurrent_iter_sees_no_stale_root() {
    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(1, 1), "w1");
    let mut captured: Option<EntriesIter> = None;
    tree.clear_inner(|| {
        let iter = tree.iter_entries();
        assert!(
            iter.pending.is_some(),
            "iterator created before root tenants are cleared must capture pending root"
        );
        captured = Some(iter);
    });
    let yielded: Vec<_> = captured
        .expect("callback must run during clear_inner")
        .collect();
    assert!(
        yielded.is_empty(),
        "iterator observed after clear() returned must never yield stale entries: {yielded:?}"
    );
}

fn assert_fused_matches_pair(ops: &[(Vec<TokenId>, &str)]) {
    let pair = TokenTree::new();
    let fused = TokenTree::new();
    for (tokens, tenant) in ops {
        let r_pair = pair.match_prefix_with_counts(tokens);
        pair.insert_tokens(tokens, tenant);

        let r_fused = fused.match_and_insert(tokens, tenant);

        assert_eq!(
            r_pair.matched_token_count, r_fused.matched_token_count,
            "matched_token_count mismatch for tenant {tenant}"
        );
        assert_eq!(
            r_pair.input_token_count, r_fused.input_token_count,
            "input_token_count mismatch"
        );
        assert_eq!(
            r_pair.tenant.as_ref(),
            r_fused.tenant.as_ref(),
            "matched tenant mismatch"
        );
        let sorted = |result: &PrefixMatchResult| {
            let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
            tenants.sort_unstable();
            tenants.into_iter().map(String::from).collect::<Vec<_>>()
        };
        assert_eq!(
            sorted(&r_pair),
            sorted(&r_fused),
            "matched_tenants mismatch for tenant {tenant}"
        );
    }
    assert_eq!(
        pair.get_tenant_token_counts(),
        fused.get_tenant_token_counts(),
        "tenant token counts diverged between pair and fused"
    );
}

#[test]
fn test_match_and_insert_equiv_fresh_and_full_match() {
    let a = make_tokens(1, 3);
    assert_fused_matches_pair(&[
        (a.clone(), "w1"), // fresh insert (single node)
        (a.clone(), "w1"), // exact re-insert (full match continue)
        (a, "w2"),         // same path, different tenant (full match, adds w2)
    ]);
}

#[test]
fn test_match_and_insert_equiv_prefix_of_child_split() {
    let long = make_tokens(1, 3);
    let short = make_tokens(1, 1); // prefix of `long` -> splits the node
    assert_fused_matches_pair(&[(long, "w1"), (short, "w2")]);
}

#[test]
fn test_match_and_insert_equiv_diverge_split() {
    let mut a = make_tokens(1, 1);
    a.extend(make_tokens(100, 1));
    let mut b = make_tokens(1, 1);
    b.extend(make_tokens(200, 1));
    assert_fused_matches_pair(&[(a, "w1"), (b, "w2")]);
}

#[test]
fn test_match_and_insert_equiv_disjoint() {
    let a = make_tokens(1, 2);
    let b = make_tokens(1000, 2);
    assert_fused_matches_pair(&[(a, "w1"), (b, "w2")]);
}

#[test]
fn test_match_and_insert_equiv_short_sequence() {
    assert_fused_matches_pair(&[(vec![1, 2, 3], "w1")]);
}

#[test]
fn test_match_and_insert_with_select_and_skip() {
    let tokens = make_tokens(1, 3);

    let via_with = TokenTree::new();
    let r = via_with.match_and_insert_with(&tokens, |_| Some("w1"));
    let pair = TokenTree::new();
    let r2 = pair.match_prefix_with_counts(&tokens);
    pair.insert_tokens(&tokens, "w1");
    assert_eq!(r.matched_token_count, r2.matched_token_count);
    assert_eq!(
        via_with.get_tenant_token_counts(),
        pair.get_tenant_token_counts()
    );

    let tree = TokenTree::new();
    tree.insert_tokens(&tokens, "w1");
    let before = tree.get_tenant_token_counts();
    let r = tree.match_and_insert_with(&tokens, |_| None);
    assert_eq!(r.matched_token_count, tokens.len()); // full match observed
    assert_eq!(
        tree.get_tenant_token_counts(),
        before,
        "None selection must not insert"
    );
}

#[test]
fn test_concurrent_match_and_insert_count_and_route_integrity() {
    const N_PREFIXES: usize = 8;
    const N_THREADS: usize = 8;
    const ITERS: usize = 3000;

    let prefixes: Vec<Vec<TokenId>> = (0..N_PREFIXES)
        .map(|j| {
            let mut v = make_tokens(1, j + 1);
            v.extend(make_tokens(10_000 + (j as u32) * 100, 1));
            v
        })
        .collect();
    let tenants: Vec<String> = (0..N_PREFIXES).map(|j| format!("t{j}")).collect();
    let lens: Vec<usize> = prefixes
        .iter()
        .map(|p| align_to_page(p.len(), PAGE_SIZE))
        .collect();

    let tree = Arc::new(TokenTree::new());
    let prefixes = Arc::new(prefixes);
    let tenants = Arc::new(tenants);

    let handles: Vec<_> = (0..N_THREADS)
        .map(|t| {
            let tree = Arc::clone(&tree);
            let prefixes = Arc::clone(&prefixes);
            let tenants = Arc::clone(&tenants);
            thread::spawn(move || {
                let mut local = [0usize; N_PREFIXES];
                for i in 0..ITERS {
                    let j = (t + i) % N_PREFIXES;
                    if t % 2 == 0 {
                        let tn = tenants[j].as_str();
                        tree.match_and_insert_with(&prefixes[j], |_| Some(tn));
                    } else {
                        tree.match_and_insert(&prefixes[j], tenants[j].as_str());
                    }
                    local[j] += 1;
                }
                local
            })
        })
        .collect();

    let mut total = [0usize; N_PREFIXES];
    for h in handles {
        let local = h.join().expect("worker panicked (deadlock/corruption)");
        for j in 0..N_PREFIXES {
            total[j] += local[j];
        }
    }

    let counts = tree.get_tenant_token_counts();
    for j in 0..N_PREFIXES {
        assert!(total[j] > 0);
        let expected = lens[j];
        let actual = counts.get(&tenants[j]).copied().unwrap_or(0);
        assert_eq!(
            actual, expected,
            "tenant {} token count diverged under concurrency: expected {expected}, got {actual}",
            tenants[j]
        );
    }

    for j in 0..N_PREFIXES {
        let r = tree.match_prefix_with_counts(&prefixes[j]);
        assert_eq!(
            r.matched_token_count, lens[j],
            "prefix {j} not fully cached after concurrent stress (route loss)"
        );
    }
}

#[test]
fn test_evict_by_size_shared_budget_lru_tenants() {
    let tree = TokenTree::new();

    for t in 0..8u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        tree.insert_tokens(&tokens, &format!("tenant{t}"));
    }
    assert_eq!(tree.total_token_size(), 8 * 2 * PAGE_SIZE);

    let max_size = 4 * 2 * PAGE_SIZE;
    tree.evict_tenant_by_size(max_size);

    assert!(tree.total_token_size() <= max_size);
    for t in 0..4u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        let result = tree.match_prefix_with_counts(&tokens);
        assert_eq!(
            result.matched_token_count, 0,
            "tenant{t} (LRU) should be evicted"
        );
        let tenant: TenantId = Arc::from(format!("tenant{t}"));
        assert_eq!(tree.tenant_token_size(&tenant), 0);
    }
    for t in 4..8u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        let result = tree.match_prefix_with_counts(&tokens);
        assert_eq!(
            result.matched_token_count,
            2 * PAGE_SIZE,
            "tenant{t} should survive"
        );
    }
}

#[test]
fn a_collection_that_waits_below_the_root_leaves_its_edges_free() {
    let tree = TokenTree::new();
    let prompt = make_tokens(1, 2);
    tree.insert_tokens(&prompt[..PAGE_SIZE], "tenant1");
    tree.insert_tokens(&prompt, "tenant1");
    let (edge, parent) = {
        let first = tree.root.children.iter().next().unwrap();
        (*first.key(), Arc::clone(first.value()))
    };
    let child = Arc::clone(parent.children.iter().next().unwrap().value());
    let handles = Arc::strong_count(&child);
    let until = Instant::now() + Duration::from_secs(60);

    let (reached, free, leaves) = thread::scope(|scope| {
        let held = parent.tenant_last_access_time.get_mut("tenant1").unwrap();
        let collector = scope.spawn(|| {
            let mut leaves = Vec::new();
            let mut witnesses = HashMap::with_hasher(FxBuildHasher);
            let mut pins = Vec::new();
            tree.collect_all_tenant_leaves(&tree.root, &mut leaves, &mut witnesses, &mut pins);
            leaves
        });
        while Arc::strong_count(&child) == handles && Instant::now() < until {
            thread::yield_now();
        }
        let reached = Arc::strong_count(&child) > handles;
        let free = !tree.root.children.try_get_mut(&edge).is_locked();
        drop(held);
        (reached, free, collector.join().unwrap())
    });

    assert!(reached, "the collection never reached the child");
    assert!(
        free,
        "the root's edge stayed locked while the collection waited below it"
    );
    assert_eq!(leaves.len(), 1);
    assert!(Arc::ptr_eq(&leaves[0].0, &child) && leaves[0].1.as_ref() == "tenant1");
}

#[test]
fn test_evict_by_size_under_budget_is_noop() {
    let tree = TokenTree::new();
    for t in 0..4u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        tree.insert_tokens(&tokens, &format!("tenant{t}"));
    }
    let counts_before = tree.get_tenant_token_counts();
    assert_eq!(tree.total_token_size(), 4 * 2 * PAGE_SIZE);

    tree.evict_tenant_by_size(4 * 2 * PAGE_SIZE);
    tree.evict_tenant_by_size(usize::MAX);

    assert_eq!(tree.get_tenant_token_counts(), counts_before);
    assert_eq!(tree.total_token_size(), 4 * 2 * PAGE_SIZE);
    for t in 0..4u32 {
        let tokens = make_tokens(t * 100_000 + 1, 2);
        assert_eq!(
            tree.match_prefix_with_counts(&tokens).matched_token_count,
            2 * PAGE_SIZE
        );
    }
}

#[test]
fn test_total_count_consistent_with_tenant_sum() {
    fn assert_consistent(tree: &TokenTree) {
        let sum: usize = tree.get_tenant_token_counts().values().sum();
        assert_eq!(
            tree.total_token_size(),
            sum,
            "total must equal per-tenant sum"
        );
    }

    let tree = TokenTree::new();
    assert_consistent(&tree);

    for t in 0..6u32 {
        let tokens = make_tokens(t * 100_000 + 1, 3);
        tree.insert_tokens(&tokens, &format!("tenant{t}"));
    }
    tree.insert_tokens(&make_tokens(1, 3), "tenant0");
    tree.match_and_insert(&make_tokens(600_001, 2), "tenant1");
    tree.match_and_insert_with(&make_tokens(700_001, 2), |_| Some("tenant2"));
    tree.match_and_insert_with(&make_tokens(800_001, 2), |_| None);
    assert_consistent(&tree);

    tree.evict_tenant(&Arc::from("tenant0"), PAGE_SIZE);
    assert_consistent(&tree);

    let total = tree.total_token_size();
    tree.evict_tenant_by_size(total / 2);
    assert_consistent(&tree);
    assert!(tree.total_token_size() <= total / 2);

    tree.remove_tenant_all(&Arc::from("tenant2"));
    assert_consistent(&tree);

    tree.evict_tenant_by_size(usize::MAX);
    assert_consistent(&tree);
    tree.clear();
    assert_consistent(&tree);
    assert_eq!(tree.total_token_size(), 0);
}

#[test]
fn test_remove_tenant_all_purges_tenant_and_keeps_others() {
    let tree = TokenTree::new();

    let mut tokens1 = make_tokens(1, 1);
    tokens1.extend(make_tokens(100, 1));
    let mut tokens2 = make_tokens(1, 1);
    tokens2.extend(make_tokens(200, 1));
    tree.insert_tokens(&tokens1, "tenant1");
    tree.insert_tokens(&tokens2, "tenant2");

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(!tree.get_tenant_token_counts().contains_key("tenant1"));
    assert!(!tree.root.tenant_last_access_time.contains_key("tenant1"));

    let r = tree.match_prefix_with_counts(&tokens1);
    assert_eq!(r.matched_token_count, PAGE_SIZE);
    assert_eq!(r.tenant.as_ref(), "tenant2");

    assert_eq!(tree.root.children.len(), 1);
    let shared = Arc::clone(tree.root.children.iter().next().unwrap().value());
    assert_eq!(shared.children.len(), 1);

    let r = tree.match_prefix_with_counts(&tokens2);
    assert_eq!(r.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(r.tenant.as_ref(), "tenant2");
}

#[test]
fn test_remove_tenant_all_prunes_unrelated_subtrees() {
    let tree = TokenTree::new();
    let target = make_tokens(1, 2);
    tree.insert_tokens(&target, "target");

    let mut unrelated = make_tokens(10_000, 1);
    for page in 1..=64 {
        unrelated.extend(make_tokens(10_000 + page * 100, 1));
        tree.insert_tokens(&unrelated, "other");
    }

    let tenant = Arc::from("target");
    let mut nodes = Vec::new();
    TokenTree::collect_tenant_nodes_pruned(&tree.root, &tenant, &mut nodes);

    assert_eq!(nodes.len(), 1);

    tree.remove_tenant_all(&tenant);
    assert!(!tree.get_tenant_token_counts().contains_key("target"));
    assert_eq!(
        tree.match_prefix_with_counts(&unrelated)
            .matched_token_count,
        unrelated.len()
    );
}

#[test]
fn stale_cleanup_keeps_a_replacement_at_the_same_page_key() {
    let tree = TokenTree::new();
    let tokens = make_tokens(700, 2);
    let page_key = page_key_of(&tokens, PAGE_SIZE);
    let victim: TenantId = Arc::from("victim");

    tree.insert_tokens(&tokens, "victim");
    let stale = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()))
        .expect("inserted child");

    stale.tenant_last_access_time.clear();
    tree.root.children.remove(&page_key);

    tree.insert_tokens(&tokens, "survivor");
    let replacement = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()))
        .expect("replacement child");
    assert!(!Arc::ptr_eq(&stale, &replacement));

    tree.cleanup_empty_ancestors_with_parent(&stale, &victim);

    let survivor = tree
        .root
        .children
        .get(&page_key)
        .map(|entry| Arc::clone(entry.value()));
    assert!(
        survivor.is_some_and(|node| Arc::ptr_eq(&node, &replacement)),
        "stale cleanup detached the replacement node"
    );
    assert_eq!(
        tree.match_prefix_with_counts(&tokens).matched_token_count,
        tokens.len(),
        "replacement subtree is no longer reachable"
    );
}

#[test]
fn test_remove_tenant_all_sole_owner_detaches_subtree() {
    let tree = TokenTree::new();
    tree.insert_tokens(&make_tokens(500, 1), "tenant1");
    tree.insert_tokens(&make_tokens(500, 3), "tenant1");
    assert!(!tree.root.children.is_empty());

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(tree.root.children.is_empty());
    assert!(!tree.get_tenant_token_counts().contains_key("tenant1"));
    let r = tree.match_prefix_with_counts(&make_tokens(500, 3));
    assert_eq!(r.matched_token_count, 0);
}

fn roundtrip_at_page_size(page: usize) {
    let tree = TokenTree::with_config(page, EvictionPolicy::default());
    let seq: Vec<TokenId> = (0..(3 * page) as u32).collect();

    tree.insert_tokens(&seq[..page - 1], "w1");
    assert_eq!(tree.match_prefix_with_counts(&seq).matched_token_count, 0);

    tree.insert_tokens(&seq, "w1");
    let full = tree.match_prefix_with_counts(&seq);
    assert_eq!(full.matched_token_count, 3 * page);
    assert_eq!(full.tenant.as_ref(), "w1");
    assert_eq!(
        tree.match_prefix_with_counts(&seq[..2 * page])
            .matched_token_count,
        2 * page
    );

    let mut fork: Vec<TokenId> = seq[..page].to_vec();
    fork.extend((0..(2 * page) as u32).map(|i| 900_000 + i));
    tree.insert_tokens(&fork, "w2");
    let forked = tree.match_prefix_with_counts(&fork);
    assert_eq!(forked.matched_token_count, 3 * page);
    assert_eq!(forked.tenant.as_ref(), "w2");
    let mut partial: Vec<TokenId> = seq[..page].to_vec();
    partial.extend([1_000_001, 1_000_002]);
    assert_eq!(
        tree.match_prefix_with_counts(&partial).matched_token_count,
        page
    );
}

#[test]
fn configurable_page_size_roundtrip() {
    for page in [1, 3, 16, 512, 4096] {
        roundtrip_at_page_size(page);
    }
}

#[test]
fn per_tree_page_size_is_independent() {
    let coarse = TokenTree::with_config(512, EvictionPolicy::default());
    let seq: Vec<TokenId> = (0..600).collect();
    coarse.insert_tokens(&seq, "w1");
    // 600 tokens = one 512 page; the 88-token tail is uncacheable.
    assert_eq!(
        coarse.match_prefix_with_counts(&seq).matched_token_count,
        512
    );

    let fine = TokenTree::new();
    fine.insert_tokens(&seq, "w1");
    assert_eq!(fine.match_prefix_with_counts(&seq).matched_token_count, 592);
}

#[test]
fn page_prefix_count_equals_the_rounded_token_wise_count() {
    fn token_wise(a: &[TokenId], b: &[TokenId], page: usize) -> usize {
        let common = a.iter().zip(b).take_while(|(a, b)| a == b).count();
        align_to_page(common, page)
    }
    for page in [1usize, 3, 16, 512] {
        let lens = [
            0,
            1,
            page - 1,
            page,
            page + 1,
            2 * page,
            2 * page + 3,
            5 * page,
        ];
        for &la in &lens {
            for &lb in &lens {
                let a: Vec<TokenId> = (0..la as u32).collect();
                let b: Vec<TokenId> = (0..lb as u32).collect();
                assert_eq!(
                    common_page_prefix(&a, &b, page),
                    token_wise(&a, &b, page),
                    "equal runs of {la} and {lb} tokens, page {page}"
                );
                let shorter = la.min(lb);
                let edges = [
                    0,
                    1,
                    page - 1,
                    page,
                    page + 1,
                    2 * page - 1,
                    2 * page,
                    2 * page + 1,
                ];
                for d in edges.into_iter().chain([shorter.saturating_sub(1)]) {
                    if d >= shorter {
                        continue;
                    }
                    let mut b = b.clone();
                    b[d] = u32::MAX;
                    assert_eq!(
                        common_page_prefix(&a, &b, page),
                        token_wise(&a, &b, page),
                        "runs of {la} and {lb} tokens differing at {d}, page {page}"
                    );
                }
            }
        }
    }
}

#[test]
fn partial_page_tails_match_the_whole_pages_before_them() {
    let tree = TokenTree::new();
    let seq: Vec<TokenId> = (0..(2 * PAGE_SIZE + 5) as u32).collect();
    tree.insert_tokens(&seq, "w1");
    assert_eq!(
        tree.match_prefix_with_counts(&seq).matched_token_count,
        2 * PAGE_SIZE
    );

    let mut fork = seq.clone();
    fork[PAGE_SIZE + 5] = 9_999;
    assert_eq!(
        tree.match_prefix_with_counts(&fork).matched_token_count,
        PAGE_SIZE
    );

    let mut longer = seq.clone();
    longer.extend(1_000..1_040);
    assert_eq!(
        tree.match_prefix_with_counts(&longer).matched_token_count,
        2 * PAGE_SIZE
    );

    tree.insert_tokens(&fork, "w2");
    let forked = tree.match_prefix_with_counts(&fork);
    assert_eq!(forked.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(forked.tenant.as_ref(), "w2");
    let original = tree.match_prefix_with_counts(&seq);
    assert_eq!(original.matched_token_count, 2 * PAGE_SIZE);
    assert_eq!(original.tenant.as_ref(), "w1");

    assert_eq!(
        tree.match_and_insert(&fork, "w2").matched_token_count,
        2 * PAGE_SIZE
    );
    assert_eq!(
        tree.match_and_insert(&longer, "w1").matched_token_count,
        2 * PAGE_SIZE
    );
}

fn path_nodes(tree: &TokenTree, tokens: &[TokenId]) -> Vec<NodeRef> {
    let mut nodes = Vec::new();
    let mut current = Arc::clone(&tree.root);
    let mut remaining = &tokens[..align_to_page(tokens.len(), tree.page_size)];
    while remaining.len() >= tree.page_size {
        let key = page_key_of(remaining, tree.page_size);
        let child = Arc::clone(current.children.get(&key).expect("edge").value());
        let len = child.token_len();
        remaining = &remaining[len..];
        nodes.push(Arc::clone(&child));
        current = child;
    }
    nodes
}

fn reachable_tokens(tree: &TokenTree, tenant: &str) -> usize {
    fn walk(node: &NodeRef, tenant: &str) -> usize {
        node.children
            .iter()
            .map(|child| {
                let child = child.value();
                let owned = if child.tenant_last_access_time.contains_key(tenant) {
                    child.token_len()
                } else {
                    0
                };
                owned + walk(child, tenant)
            })
            .sum()
    }
    walk(&tree.root, tenant)
}

fn hit_counts(nodes: &[NodeRef]) -> Vec<u64> {
    nodes
        .iter()
        .map(|node| node.hit_count.load(Ordering::Relaxed))
        .collect()
}

#[test]
fn test_match_and_insert_with_lfu_hit_counts_match_two_pass() {
    let short = make_tokens(1, 2);
    let long = make_tokens(1, 3); // splits `short` into a 2-page node + 1-page child

    let fused = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    let two_pass = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    for tree in [&fused, &two_pass] {
        tree.insert_tokens(&short, "w1");
        tree.insert_tokens(&long, "w1");
    }
    assert_eq!(path_nodes(&fused, &long).len(), 2);

    for route in ["w1", "w2"] {
        fused.match_and_insert_with(&long, |_| Some(route));
        two_pass.match_prefix_with_counts(&long);
        two_pass.insert_tokens(&long, route);
        assert_eq!(
            hit_counts(&path_nodes(&fused, &long)),
            hit_counts(&path_nodes(&two_pass, &long)),
            "route to {route}"
        );
        assert_eq!(
            fused.get_tenant_token_counts(),
            two_pass.get_tenant_token_counts()
        );
    }
    // The 2-page node: 2 inserts + 2 per request; its child: 1 insert + 2
    // per request. One hit from the match and one from the replay each time.
    assert_eq!(hit_counts(&path_nodes(&fused, &long)), vec![6, 5]);

    let pq = make_tokens(500, 2);
    let p = pq[..PAGE_SIZE].to_vec();
    let mut pr = p.clone();
    pr.extend(make_tokens(900, 1));
    let fused_part = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    let two_part = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    for tree in [&fused_part, &two_part] {
        tree.insert_tokens(&pq, "w1");
    }
    fused_part.match_and_insert(&p, "w1");
    two_part.match_prefix_with_counts(&p);
    two_part.insert_tokens(&p, "w1");
    let part_nodes = path_nodes(&fused_part, &pq);
    assert_eq!(
        hit_counts(&part_nodes),
        hit_counts(&path_nodes(&two_part, &pq))
    );
    assert_eq!(hit_counts(&part_nodes), vec![3, 2]);

    let fused_div = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    let two_div = TokenTree::with_config(PAGE_SIZE, EvictionPolicy::Lfu);
    for tree in [&fused_div, &two_div] {
        tree.insert_tokens(&pq, "w1");
    }
    fused_div.match_and_insert(&pr, "w1");
    two_div.match_prefix_with_counts(&pr);
    two_div.insert_tokens(&pr, "w1");
    assert_eq!(
        hit_counts(&path_nodes(&fused_div, &pq)),
        hit_counts(&path_nodes(&two_div, &pq))
    );
    assert_eq!(
        hit_counts(&path_nodes(&fused_div, &pr)),
        hit_counts(&path_nodes(&two_div, &pr))
    );
    assert_eq!(hit_counts(&path_nodes(&fused_div, &pr)), vec![3, 1]);
}

#[test]
fn test_match_and_insert_with_reattaches_after_eviction_during_select() {
    let tokens = make_tokens(1, 3);
    let tree = TokenTree::new();
    tree.insert_tokens(&tokens, "w1");
    tree.insert_tokens(&tokens, "w2");
    assert_eq!(path_nodes(&tree, &tokens).len(), 1);

    let mut evicted: Option<&'static str> = None;
    let result = tree.match_and_insert_with(&tokens, |matched| {
        assert_eq!(matched.matched_token_count, tokens.len());
        let stamped: &'static str = match matched.tenant.as_ref() {
            "w1" => "w1",
            "w2" => "w2",
            other => panic!("unexpected tenant {other}"),
        };
        evicted = Some(stamped);
        tree.remove_tenant_all(&intern_tenant(stamped));
        Some(stamped)
    });
    assert_eq!(result.matched_token_count, tokens.len());
    let evicted = evicted.expect("select ran");
    let other = if evicted == "w1" { "w2" } else { "w1" };

    for node in path_nodes(&tree, &tokens) {
        assert!(
            node.tenant_last_access_time.contains_key(evicted),
            "replay must re-attach the evicted tenant {evicted}"
        );
        assert!(node.tenant_last_access_time.contains_key(other));
    }
    let counts = tree.get_tenant_token_counts();
    assert_eq!(
        counts.get(evicted),
        Some(&tokens.len()),
        "replay must re-credit the path to {evicted}"
    );
    assert_eq!(counts.get(other), Some(&tokens.len()));
}

#[test]
fn test_match_and_insert_with_detached_path_node_keeps_count_reachable() {
    let tree = TokenTree::new();
    let prefix = make_tokens(1, 2);
    let w1 = intern_tenant("w1");
    tree.insert_tokens(&prefix, "w1"); // one 2-page node; w1 is its only tenant
    assert_eq!(path_nodes(&tree, &prefix).len(), 1);

    let mut tokens = prefix.clone();
    tokens.extend(make_tokens(9_001, 1));

    let result = tree.match_and_insert_with(&tokens, |matched| {
        assert_eq!(matched.matched_token_count, prefix.len());
        assert_eq!(matched.tenant.as_ref(), "w1");
        tree.evict_tenant(&w1, 0);
        assert!(
            tree.root.children.is_empty(),
            "the eviction detaches the emptied node"
        );
        assert_eq!(tree.tenant_token_size(&w1), 0);
        Some("w1")
    });
    assert_eq!(result.matched_token_count, prefix.len());

    let reachable = reachable_tokens(&tree, "w1");
    assert_eq!(
        tree.tenant_token_size(&w1),
        reachable,
        "w1's count must equal the tokens it holds on reachable nodes"
    );
    assert_eq!(tree.total_token_size(), reachable);
    let cached = tree.match_prefix_with_counts(&tokens);
    assert_eq!(
        cached.matched_token_count,
        tokens.len(),
        "the prompt must be cached for w1"
    );
    assert_eq!(cached.tenant.as_ref(), "w1");
}

#[test]
fn test_match_and_insert_with_counts_stay_reachable_under_injected_evictions() {
    // splitmix64: the same sequence on every platform and toolchain.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    const TENANTS: usize = 4;
    const PAGE_ALPHABET: u32 = 6;
    const MAX_PAGES: u64 = 4;
    const REQUESTS: usize = 2_000;

    let names: Vec<String> = (0..TENANTS).map(|i| format!("w{i}")).collect();
    let tree = TokenTree::new();
    let mut rng = 0x5EED_u64;
    for request in 0..REQUESTS {
        let pages = 1 + (next(&mut rng) % MAX_PAGES) as usize;
        let mut prompt = Vec::with_capacity(pages * PAGE_SIZE);
        for _ in 0..pages {
            let page = (next(&mut rng) % u64::from(PAGE_ALPHABET)) as u32;
            prompt.extend(make_tokens(1 + page * 1_000, 1));
        }
        let route = &names[(next(&mut rng) % TENANTS as u64) as usize];
        let victim = intern_tenant(&names[(next(&mut rng) % TENANTS as u64) as usize]);
        let budget = (next(&mut rng) % 5) as usize * PAGE_SIZE;
        let eviction = next(&mut rng) % 4;

        tree.match_and_insert_with(&prompt, |_| {
            match eviction {
                0 => tree.evict_tenant(&victim, budget),
                1 => tree.evict_tenant_by_size(budget * TENANTS),
                2 => tree.remove_tenant_all(&victim),
                _ => {}
            }
            Some(route.as_str())
        });

        for name in &names {
            assert_eq!(
                tree.tenant_token_size(&intern_tenant(name)),
                reachable_tokens(&tree, name),
                "request {request}: {name}'s count vs the tokens it holds on reachable nodes"
            );
        }
        assert_eq!(
            tree.total_token_size(),
            tree.get_tenant_token_counts().values().sum::<usize>(),
            "request {request}: total vs the per-tenant sum"
        );
        assert_eq!(
            tree.match_prefix_with_counts(&prompt).matched_token_count,
            prompt.len(),
            "request {request}: the prompt is cached"
        );
        for node in path_nodes(&tree, &prompt) {
            assert!(
                node.tenant_last_access_time.contains_key(route.as_str()),
                "request {request}: {route} owns the whole prompt"
            );
        }
    }
}

#[test]
fn test_touch_any_tenant_reports_only_a_stamped_tenant() {
    let node = Node::new(&make_tokens(1, 1), PAGE_SIZE);
    let (w1, w2) = (intern_tenant("w1"), intern_tenant("w2"));
    node.touch_tenant(&w1, 1, false);
    node.touch_tenant(&w2, 2, false);

    *node.last_tenant.write() = Some(w1.clone());
    let picked = node.touch_any_tenant(10, false).expect("owned node");
    assert!(Arc::ptr_eq(&picked, &w1));
    assert_eq!(*node.tenant_last_access_time.get("w1").expect("w1"), 10);
    assert_eq!(*node.tenant_last_access_time.get("w2").expect("w2"), 2);

    node.tenant_last_access_time.remove("w1");
    let picked = node
        .touch_any_tenant(32, false)
        .expect("w2 still owns the node");
    assert!(Arc::ptr_eq(&picked, &w2), "picked {picked}");
    assert_eq!(*node.tenant_last_access_time.get("w2").expect("w2"), 32);
    assert!(
        !node.tenant_last_access_time.contains_key("w1"),
        "a match must not re-attach an evicted tenant"
    );
    // 32 & 0xF == 0: the cache refresh names the tenant actually stamped.
    assert!(node
        .last_tenant
        .read()
        .as_ref()
        .is_some_and(|t| Arc::ptr_eq(t, &w2)));

    node.touch_tenant(&w1, 40, false);
    *node.last_tenant.write() = None;
    let first_in_order = node
        .tenant_last_access_time
        .iter()
        .next()
        .map(|entry| Arc::clone(entry.key()))
        .expect("two owners");
    let other = if first_in_order.as_ref() == "w1" {
        &w2
    } else {
        &w1
    };
    node.tenant_last_access_time.remove(first_in_order.as_ref());
    let picked = node.touch_any_tenant(41, false).expect("one owner left");
    assert!(Arc::ptr_eq(&picked, other), "picked {picked}");
    assert_eq!(
        *node
            .tenant_last_access_time
            .get(other.as_ref())
            .expect("other"),
        41
    );
    assert!(!node
        .tenant_last_access_time
        .contains_key(first_in_order.as_ref()));

    node.tenant_last_access_time.remove(other.as_ref());
    assert!(node.touch_any_tenant(42, false).is_none());
    assert!(node.tenant_last_access_time.is_empty());
}

#[test]
fn test_any_tenant_lookups_write_the_cache_on_a_miss() {
    let node = Node::new(&make_tokens(1, 1), PAGE_SIZE);
    let w1 = intern_tenant("w1");
    // ts 1: the one-in-sixteen refresh does not fire; the cache stays empty.
    node.touch_tenant(&w1, 1, false);
    assert!(node.last_tenant.read().is_none());

    let picked = node.get_any_tenant().expect("owned node");
    assert!(Arc::ptr_eq(&picked, &w1));
    assert!(node
        .last_tenant
        .read()
        .as_ref()
        .is_some_and(|t| Arc::ptr_eq(t, &w1)));

    let w2 = intern_tenant("w2");
    node.touch_tenant(&w2, 2, false);
    node.tenant_last_access_time.remove("w1");
    let picked = node.touch_any_tenant(3, false).expect("w2 owns the node");
    assert!(Arc::ptr_eq(&picked, &w2));
    assert!(node
        .last_tenant
        .read()
        .as_ref()
        .is_some_and(|t| Arc::ptr_eq(t, &w2)));
    assert_eq!(*node.tenant_last_access_time.get("w2").expect("w2"), 3);

    node.tenant_last_access_time.remove("w2");
    assert!(node.touch_any_tenant(4, false).is_none());
    assert!(node.get_any_tenant().is_none());
    assert!(node.tenant_last_access_time.is_empty());
}

#[test]
fn a_tenant_maps_key_is_one_word() {
    assert_eq!(size_of_val(&intern_tenant("w1")), size_of::<usize>());
}

#[test]
fn a_tenant_maps_key_owns_no_count() {
    fn needs_drop_of<T>(_: &T) -> bool {
        std::mem::needs_drop::<T>()
    }
    assert!(!needs_drop_of(&intern_tenant("w1")));
}

fn hashed_nodes(tree: &TokenTree) -> Vec<(Vec<TokenId>, NodeRef)> {
    fn walk(node: &NodeRef, path: &mut Vec<TokenId>, out: &mut Vec<(Vec<TokenId>, NodeRef)>) {
        for child in &node.children {
            let child = child.value();
            let edge = child.tokens_slice().to_vec();
            path.extend_from_slice(&edge);
            if child.path_hash.load(Ordering::Relaxed) != 0 {
                out.push((path.clone(), Arc::clone(child)));
            }
            walk(child, path, out);
            path.truncate(path.len() - edge.len());
        }
    }
    let mut out = Vec::new();
    walk(&tree.root, &mut Vec::new(), &mut out);
    out
}

fn assert_hashes_name_live_nodes(tree: &TokenTree) {
    let nodes = hashed_nodes(tree);
    assert_eq!(
        tree.hashed.len(),
        nodes.len(),
        "one entry per hashed node, no stale entry"
    );
    for (_, node) in &nodes {
        let hash = node.path_hash.load(Ordering::Relaxed);
        let named = tree
            .hashed
            .get(&hash)
            .and_then(|entry| entry.value().upgrade())
            .expect("the map names a live node");
        assert!(Arc::ptr_eq(&named, node), "the map names this node");
    }
}

fn tenant(name: &str) -> TenantId {
    Arc::from(name)
}

#[test]
fn a_hashed_insert_resolves_by_hash_and_attaches_along_the_whole_path() {
    let tree = TokenTree::new();
    let path = make_tokens(0, 2);
    let hash = crate::hash_token_path(&path);
    tree.insert_tokens_with_hash(&path, "t1", hash);
    assert_eq!(tree.hashed_paths(), 1);

    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    let matched = tree.match_prefix_with_counts(&path);
    assert_eq!(matched.matched_token_count, 2 * PAGE_SIZE);
    assert!(matched.matched_tenants.iter().any(|t| &**t == "t2"));

    assert!(!tree.insert_tenant_by_hash(crate::hash_token_path(&make_tokens(1_000, 2)), "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn the_hash_names_the_aligned_path_and_a_sequence_under_one_page_records_nothing() {
    let tree = TokenTree::new();
    let mut unaligned = make_tokens(0, 2);
    unaligned.extend(32..40);
    let hash = crate::hash_token_path(&unaligned);
    tree.insert_tokens_with_hash(&unaligned, "t1", hash);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);

    let short: Vec<TokenId> = (0..(PAGE_SIZE as u32 - 1)).collect();
    tree.insert_tokens_with_hash(&short, "t1", crate::hash_token_path(&short));
    tree.match_and_insert_with_hash(&short, Some(crate::hash_token_path(&short)), |_| Some("t1"));
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(crate::hash_token_path(&short), "t2"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn two_tails_over_one_aligned_path_leave_one_hash_on_their_node() {
    let tree = TokenTree::new();
    let base = make_tokens(0, 2);
    let mut first = base.clone();
    first.push(100);
    let mut second = base.clone();
    second.extend([200, 201]);
    let (older, newer) = (
        crate::hash_token_path(&first),
        crate::hash_token_path(&second),
    );
    tree.insert_tokens_with_hash(&first, "t1", older);
    tree.match_and_insert_with_hash(&second, Some(newer), |_| Some("t1"));
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(older, "t2"));
    assert!(tree.insert_tenant_by_hash(newer, "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert_hashes_name_live_nodes(&tree);

    tree.insert_tokens_with_hash(&first, "t1", older);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(older, "t3"));
    assert!(!tree.insert_tenant_by_hash(newer, "t3"));
    assert_hashes_name_live_nodes(&tree);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(older, "t4"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_repaired_path_leaves_a_requests_hash_in_place_and_names_an_unnamed_node() {
    let tree = TokenTree::new();
    let base = make_tokens(0, 2);
    let mut tailed = base.clone();
    tailed.push(100);
    let (request, aligned) = (
        crate::hash_token_path(&tailed),
        crate::hash_token_path(&base),
    );
    tree.insert_tokens_with_hash(&tailed, "t1", request);
    tree.insert_tokens_with_hash_unless_named(&base, "t2", aligned);
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert!(tree.insert_tenant_by_hash(request, "t3"));
    assert!(!tree.insert_tenant_by_hash(aligned, "t3"));

    let other = make_tokens(1_000, 1);
    tree.insert_tokens(&other, "t1");
    tree.insert_tokens_with_hash_unless_named(&other, "t2", crate::hash_token_path(&other));
    assert_eq!(tree.hashed_paths(), 2);
    assert!(tree.insert_tenant_by_hash(crate::hash_token_path(&other), "t3"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_repair_that_loses_the_claim_to_the_same_hash_keeps_the_shared_entry() {
    // The repair's stale read is simulated by calling the claim directly after the request's
    // record.
    let tree = TokenTree::new();
    let path = make_tokens(0, 2);
    let hash = crate::hash_token_path(&path);
    tree.insert_tokens_with_hash(&path, "t1", hash);
    let (_, node) = hashed_nodes(&tree)
        .pop()
        .expect("the request named the node");
    tree.claim_unless_named(&node, hash);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(
        tree.insert_tenant_by_hash(hash, "t2"),
        "a peer's delta still finds the node"
    );
    assert_hashes_name_live_nodes(&tree);

    let other = crate::hash_token_path(&make_tokens(5_000, 2));
    tree.claim_unless_named(&node, other);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(other, "t3"));
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn an_eviction_pass_drops_an_entry_whose_node_is_gone() {
    let tree = TokenTree::new();
    let path = make_tokens(0, 1);
    tree.insert_tokens_with_hash(&path, "t1", crate::hash_token_path(&path));
    tree.hashed.insert(7, Weak::new());
    assert_eq!(tree.hashed_paths(), 2);
    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_plain_insert_records_no_hash() {
    let tree = TokenTree::new();
    let path = make_tokens(0, 2);
    tree.insert_tokens(&path, "t1");
    tree.match_and_insert(&path, "t2");
    tree.match_and_insert_with_hash(&path, None, |_| Some("t3"));
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(crate::hash_token_path(&path), "t4"));
}

#[test]
fn the_fused_walk_records_the_hash_at_the_node_the_path_ends_at() {
    let tree = TokenTree::new();
    let (a, b, c) = branching_paths();
    let shared = a[..PAGE_SIZE].to_vec();
    let hashes = [
        crate::hash_token_path(&a),
        crate::hash_token_path(&b),
        crate::hash_token_path(&c),
        crate::hash_token_path(&shared),
    ];
    tree.match_and_insert_with_hash(&a, Some(hashes[0]), |_| Some("t1"));
    tree.match_and_insert_with_hash(&b, Some(hashes[1]), |_| Some("t1"));
    tree.match_and_insert_with_hash(&c, Some(hashes[2]), |_| Some("t1"));
    tree.match_and_insert_with_hash(&shared, Some(hashes[3]), |_| Some("t1"));
    tree.match_and_insert_with_hash(&a, Some(hashes[0]), |_| Some("t2"));
    tree.match_and_insert_with_hash(&b, None, |_| Some("t2"));
    assert_eq!(tree.hashed_paths(), 4);
    assert_hashes_name_live_nodes(&tree);

    for hash in hashes {
        assert!(tree.insert_tenant_by_hash(hash, "t3"));
    }
    assert_eq!(
        tree.tenant_token_size(&tenant("t3")),
        PAGE_SIZE + (a.len() - PAGE_SIZE) + (b.len() - PAGE_SIZE) + (c.len() - PAGE_SIZE)
    );
}

#[test]
fn a_split_leaves_the_hash_on_the_node_that_keeps_the_path() {
    let tree = TokenTree::new();
    let (a, b, _) = branching_paths();
    let hash = crate::hash_token_path(&a);
    tree.insert_tokens_with_hash(&a, "t1", hash);
    tree.insert_tokens(&b, "t1");
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_token_size(&tenant("t2")), a.len());
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn eviction_forgets_a_hash_with_its_node_oldest_first() {
    let tree = TokenTree::new();
    let (alpha, bravo) = (make_tokens(0, 1), make_tokens(1_000, 1));
    let older = crate::hash_token_path(&alpha);
    let newer = crate::hash_token_path(&bravo);
    tree.insert_tokens_with_hash(&alpha, "t1", older);
    tree.insert_tokens_with_hash(&bravo, "t1", newer);

    tree.evict_tenant_by_size(PAGE_SIZE);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(older, "t2"));
    assert!(tree.insert_tenant_by_hash(newer, "t2"));
    assert_hashes_name_live_nodes(&tree);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(newer, "t3"));
}

#[test]
fn a_working_set_within_the_budget_keeps_every_hash() {
    let tree = TokenTree::new();
    let paths: Vec<Vec<TokenId>> = (0..20).map(|i| make_tokens(i * 10_000, 3)).collect();
    for path in &paths {
        tree.insert_tokens_with_hash(path, "t1", crate::hash_token_path(path));
    }
    tree.evict_tenant_by_size(tree.total_token_size());
    assert_eq!(tree.hashed_paths(), 20);
    for path in &paths {
        assert!(tree.insert_tenant_by_hash(crate::hash_token_path(path), "t2"));
    }
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn re_inserting_a_path_keeps_one_entry() {
    let tree = TokenTree::new();
    let path = make_tokens(0, 2);
    let hash = crate::hash_token_path(&path);
    for who in ["t1", "t2", "t1"] {
        tree.insert_tokens_with_hash(&path, who, hash);
    }
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_token_size(&tenant("t3")), 2 * PAGE_SIZE);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn removing_a_tenant_everywhere_forgets_the_hashes_of_the_nodes_it_empties() {
    let tree = TokenTree::new();
    let (mine, shared) = (make_tokens(0, 1), make_tokens(1_000, 1));
    tree.insert_tokens_with_hash(&mine, "t1", crate::hash_token_path(&mine));
    tree.insert_tokens_with_hash(&shared, "t1", crate::hash_token_path(&shared));
    tree.insert_tokens(&shared, "t2");
    tree.remove_tenant_all(&tenant("t1"));
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(crate::hash_token_path(&mine), "t3"));
    assert!(tree.insert_tenant_by_hash(crate::hash_token_path(&shared), "t3"));
    assert_hashes_name_live_nodes(&tree);
    tree.clear();
    assert_eq!(tree.hashed_paths(), 0);
}

#[test]
fn hashes_name_live_nodes_through_random_inserts_and_evictions() {
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    let mut rng = StdRng::seed_from_u64(1377);
    let mut pool: Vec<Vec<TokenId>> = Vec::new();
    for conversation in 0..60u32 {
        let mut tokens = make_tokens(conversation % 4 * 100_000, 1);
        for turn in 0..5u32 {
            tokens.extend(make_tokens(
                1_000_000 + conversation * 1_000 + turn * 100,
                1,
            ));
            pool.push(tokens.clone());
            let mut tailed = tokens.clone();
            let tail = 1 + conversation % (PAGE_SIZE as u32 - 1);
            tailed.extend(2_000_000 + turn..2_000_000 + turn + tail);
            pool.push(tailed);
        }
    }
    let tenants = ["t1", "t2", "t3", "t4"];
    let tree = TokenTree::new();
    for _ in 0..20_000 {
        let tokens = &pool[rng.random_range(0..pool.len())];
        let who = tenants[rng.random_range(0..tenants.len())];
        match rng.random_range(0..10) {
            0 => {
                tree.evict_tenant_by_size(rng.random_range(0..3_000));
                assert_hashes_name_live_nodes(&tree);
            }
            1 | 2 => {
                if tree.insert_tenant_by_hash(crate::hash_token_path(tokens), who) {
                    assert_eq!(
                        tree.match_prefix_with_counts(tokens).matched_token_count,
                        align_to_page(tokens.len(), PAGE_SIZE)
                    );
                }
            }
            3 => tree.insert_tokens(tokens, who),
            4..=6 => tree.insert_tokens_with_hash(tokens, who, crate::hash_token_path(tokens)),
            _ => {
                tree.match_and_insert_with_hash(
                    tokens,
                    Some(crate::hash_token_path(tokens)),
                    |_| Some(who),
                );
            }
        }
    }
    assert_hashes_name_live_nodes(&tree);
    for who in tenants {
        tree.remove_tenant_all(&tenant(who));
    }
    assert_eq!(tree.hashed_paths(), 0);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn test_remove_tenant_all_beside_inserts_keeps_prompts_counted() {
    let tree = TokenTree::new();
    let purged = tenant("tenant1");
    let written = AtomicUsize::new(0);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            for prompt in 0..4_000_000_u32 {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                tree.match_and_insert(&make_tokens(prompt * 1_000, 4), "tenant1");
                written.fetch_add(1, Ordering::Relaxed);
            }
        });
        let until = Instant::now() + Duration::from_secs(60);
        loop {
            if Instant::now() >= until {
                // The writer stops too: `thread::scope` joins it ahead of
                // the panic, and it would write on with no purge.
                done.store(true, Ordering::Relaxed);
                panic!("no purge ran beside 50 inserts");
            }
            if tree.tenant_token_size(&purged) < 500 * 4 * PAGE_SIZE {
                thread::yield_now();
                continue;
            }
            let before = written.load(Ordering::Relaxed);
            tree.remove_tenant_all(&purged);
            if written.load(Ordering::Relaxed) >= before + 50 {
                break;
            }
        }
        done.store(true, Ordering::Relaxed);
    });

    let standing: usize = tree.iter_entries().map(|(prompt, _)| prompt.len()).sum();
    let counted = tree.tenant_token_size(&purged);
    assert!(
        counted >= standing,
        "{standing} tokens stand in the tree, {counted} are counted"
    );
}

#[test]
fn a_removal_beside_a_split_leaves_no_count_without_a_node() {
    let tree = TokenTree::new();
    let (purged, prompt) = (tenant("tenant1"), make_tokens(1, 2));
    tree.insert_tokens(&prompt, "tenant1");
    let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
    let entered = AtomicBool::new(false);
    let until = Instant::now() + Duration::from_secs(60);

    let key = page_key_of(&prompt, PAGE_SIZE);
    thread::scope(|scope| {
        let held = node.write_lock().lock();
        scope.spawn(|| tree.insert_tokens(&prompt[..PAGE_SIZE], "tenant2"));
        while !matches!(
            tree.root.children.try_get(&key),
            dashmap::try_result::TryResult::Locked
        ) {
            assert!(Instant::now() < until, "the split never asked to write");
            thread::yield_now();
        }
        scope.spawn(|| {
            entered.store(true, Ordering::Relaxed);
            tree.remove_tenant_and_cleanup(&node, &purged, 0);
        });
        while !entered.load(Ordering::Relaxed) {
            thread::yield_now();
        }
        let waited = Instant::now() + Duration::from_millis(50);
        while node.tenant_last_access_time.contains_key("tenant1") && Instant::now() < waited {
            thread::yield_now();
        }
        drop(held);
    });

    assert_eq!(node.token_len(), PAGE_SIZE);
    tree.remove_tenant_all(&purged);
    assert!(
        !tree.get_tenant_token_counts().contains_key("tenant1"),
        "{} tokens are counted for a tenant no node names",
        tree.tenant_token_size(&purged)
    );
}

#[test]
fn a_purge_beside_splits_by_another_tenant_leaves_the_purged_nothing_counted() {
    const GROUPS: u32 = 2_000;
    const FAN: u32 = 10;
    type Row<'a> = (
        &'a str,
        &'a (dyn Fn(u32, u32, u32, &str) + Sync),
        &'a dyn Fn(),
        &'a dyn Fn() -> usize,
    );
    let purged = tenant("worker-a");
    let (tokens, texts) = (TokenTree::new(), crate::string_tree::Tree::new());
    let prompt = |group: u32, leaf: u32, third: u32| {
        let second = group * 100_000 + (leaf + 1) * 1_000;
        let mut prompt = make_tokens(group * 100_000, 1);
        prompt.extend(make_tokens(second, 1));
        prompt.extend(make_tokens(second + third, 1));
        prompt
    };
    let text = |group: u32, leaf: u32, third: u32| {
        format!("group {group:04} of the head, leaf {leaf:02} of the middle, the tail {third}")
    };
    let rows: [Row<'_>; 2] = [
        (
            "token tree",
            &|group, leaf, third, tenant| tokens.insert_tokens(&prompt(group, leaf, third), tenant),
            &|| tokens.remove_tenant_all(&purged),
            &|| tokens.tenant_token_size(&purged),
        ),
        (
            "string tree",
            &|group, leaf, third, tenant| texts.insert_text(&text(group, leaf, third), tenant),
            &|| texts.remove_tenant_all(&purged),
            &|| texts.tenant_char_size(&purged),
        ),
    ];

    let left = rows.map(|(tree, insert, purge, counted)| {
        for group in 0..GROUPS {
            for leaf in 0..FAN {
                insert(group, leaf, 100, "worker-a");
            }
        }
        let splitting = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                for group in 0..GROUPS {
                    for leaf in 0..FAN {
                        insert(group, leaf, 200, "worker-b");
                        splitting.store(true, Ordering::Relaxed);
                    }
                }
            });
            while !splitting.load(Ordering::Relaxed) {
                thread::yield_now();
            }
            purge();
        });
        (tree, counted())
    });
    assert_eq!(
        left,
        [("token tree", 0), ("string tree", 0)],
        "what each tree still counts for the purged tenant"
    );
}

#[test]
fn test_present_tenant_writes_no_root_row() {
    let written = || crate::common::TENANT_ROW_WRITES.with(|writes| writes.get());
    let tree = TokenTree::new();
    let tokens: Vec<TokenId> = (0..1024).collect();
    let before = written();

    tree.insert_tokens(&tokens, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "a new tenant takes its two root rows"
    );
    tree.insert_tokens(&tokens, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "the plain insert of a present tenant writes no row"
    );
    tree.match_and_insert(&tokens, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "the fused insert of a present tenant writes no row"
    );
    tree.match_and_insert(&tokens, "row-count-tenant-b");
    assert_eq!(
        written() - before,
        4,
        "the fused insert of a new tenant takes its two rows"
    );
    tree.insert_tokens(&tokens, "row-count-tenant-b");
    assert_eq!(
        written() - before,
        4,
        "a tenant the fused insert entered writes no row again"
    );
}

#[test]
fn dropping_the_tree_leaves_a_held_entry_its_children() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 3);
    for pages in (1..=3).rev() {
        tree.insert_tokens(&tokens[..pages * PAGE_SIZE], "w0");
    }
    let only_child = |node: &NodeRef| Arc::clone(node.children.iter().next().unwrap().value());
    let middle = only_child(&only_child(&tree.root));
    let leaf = Arc::downgrade(&only_child(&middle));

    drop(tree);
    assert_eq!(middle.children.len(), 1, "a held entry keeps its children");
    assert!(leaf.upgrade().is_some());

    drop(middle);
    assert!(leaf.upgrade().is_none(), "the last owner frees the rest");
}

#[test]
fn entry_by_hash_returns_path_and_tenants_for_live_hash() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 2);
    let hash = crate::hash_token_path(&tokens);
    assert!(tree.entry_by_hash(0).is_none());
    assert!(tree.entry_by_hash(hash).is_none());

    tree.insert_tokens_with_hash(&tokens, "http://w1:8000", hash);
    let mut split_sibling = make_tokens(1, 1);
    split_sibling.extend(make_tokens(500, 1));
    tree.insert_tokens(&split_sibling, "http://w2:8000");

    let (found_tokens, tenants) = tree.entry_by_hash(hash).expect("hashed path exists");
    assert_eq!(found_tokens, tokens);
    assert_eq!(tenants.len(), 1);
    assert_eq!(tenants[0].0.as_ref(), "http://w1:8000");
    assert!(tree.entry_by_hash(hash.wrapping_add(1)).is_none());

    let node = tree
        .hashed
        .get(&hash)
        .and_then(|e| e.value().upgrade())
        .expect("live hashed node");
    let tentative = hash.wrapping_add(2);
    tree.hashed.insert(tentative, Arc::downgrade(&node));
    assert!(
        tree.entry_by_hash(tentative).is_none(),
        "entry_by_hash must reject tentative map entries whose node carries a different hash"
    );
    tree.hashed.remove(&tentative);

    tree.remove_tenant_all(&intern_tenant("http://w1:8000"));
    assert!(tree.entry_by_hash(hash).is_none());
    assert!(tree.path_of(&node).is_none());

    let next_tokens = make_tokens(200, 1);
    tree.insert_tokens_with_hash(&next_tokens, "http://w3:8000", 77);
    assert!(tree.entry_by_hash(77).is_some());
    tree.clear();
    assert!(tree.entry_by_hash(77).is_none());
}

#[test]
fn match_and_insert_replay_refreshes_co_owner_timestamp() {
    let tree = TokenTree::new();
    let tokens = make_tokens(1, 2);
    tree.insert_tokens(&tokens, "w1");
    tree.insert_tokens(&tokens, "w2");

    let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
    let w1 = intern_tenant("w1");
    let w2 = intern_tenant("w2");
    *node.last_tenant.write() = Some(w1.clone());
    node.tenant_last_access_time.insert(w1.clone(), 1);
    node.tenant_last_access_time.insert(w2.clone(), 1);

    let matched = tree.match_and_insert_with(&tokens, |_| Some("w2"));
    assert_eq!(matched.tenant.as_ref(), "w1");
    let ts_w1 = *node.tenant_last_access_time.get(&w1).unwrap();
    let ts_w2 = *node.tenant_last_access_time.get(&w2).unwrap();
    assert!(ts_w1 > 1);
    assert_eq!(
        ts_w2, ts_w1,
        "replay must refresh a co-owning tenant that match did not stamp"
    );
    assert_eq!(tree.tenant_token_size(&tenant("w2")), tokens.len());

    *node.last_tenant.write() = Some(w1.clone());
    node.tenant_last_access_time.insert(w1.clone(), 1);
    node.tenant_last_access_time.insert(w2.clone(), 1);
    let same = tree.match_and_insert_with(&tokens, |_| Some("w1"));
    assert_eq!(same.tenant.as_ref(), "w1");
    assert!(*node.tenant_last_access_time.get(&w1).unwrap() > 1);
    assert_eq!(*node.tenant_last_access_time.get(&w2).unwrap(), 1);
}

#[test]
fn root_bitset_handles_overflow_removal_eviction_and_clear() {
    let tree = TokenTree::new();
    let names: Vec<String> = (0..70)
        .map(|i| format!("http://tok-root-bitset-{i}:8000"))
        .collect();
    let mut overflow_idx = None;
    for (i, name) in names.iter().enumerate() {
        let tokens = make_tokens((i as u32 + 1) * 100, 1);
        tree.insert_tokens(&tokens, name);
        let key = intern_tenant(name);
        assert!(tree.root_tenants.contains(key.slot()));
        if key.slot() >= 64 {
            overflow_idx = Some(i);
        }
    }
    let idx = overflow_idx.expect("at least one tenant with slot >= 64");
    let target_name = &names[idx];
    let target_key = intern_tenant(target_name);
    let target_id: TenantId = target_key.clone().into();
    let tokens = make_tokens((idx as u32 + 1) * 100, 1);

    tree.remove_tenant_all(&target_id);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(!tree.tenant_token_count.contains_key(&target_key));

    tree.match_and_insert(&tokens, target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.tenant_token_count.contains_key(&target_key));

    let newer_tokens = make_tokens(99_000, 1);
    tree.insert_tokens(&newer_tokens, "http://tok-root-bitset-newer:8000");
    tree.evict_tenant_by_size(0);
    assert!(!tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(!tree.root_tenants.contains(target_key.slot()));

    tree.match_and_insert(&tokens, target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));

    tree.drop_count_at_zero(&target_id);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.tenant_token_count.contains_key(&target_key));

    tree.evict_tenant(&target_id, 0);
    tree.drop_count_at_zero(&target_id);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.tenant_token_count.contains_key(&target_key));

    tree.insert_tokens(&tokens, target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    tree.clear();
    assert!(!tree.root_tenants.contains(target_key.slot()));
    tree.insert_tokens(&tokens, target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.tenant_token_count.contains_key(&target_key));
}

#[test]
fn node_parent_is_and_stale_parent_ptr_retries_probe() {
    let make_split_case = |fused: bool| {
        let tree = TokenTree::new();
        let mut full = make_tokens(1, 1);
        let suffix = make_tokens(500, 1);
        full.extend_from_slice(&suffix);
        tree.insert_tokens(&full, "stale-w");

        let p1_key = page_key_of(&full[..PAGE_SIZE], PAGE_SIZE);
        let p2_key = page_key_of(&suffix, PAGE_SIZE);
        let child = Arc::clone(tree.root.children.get(&p1_key).unwrap().value());
        assert!(node_parent_is(&child, &tree.root));
        assert!(!node_parent_is(&child, &child));

        let intermediate = Arc::new(Node::new(&full[..PAGE_SIZE], PAGE_SIZE));
        intermediate.set_parent(&tree.root, p1_key);
        let stale_key = intern_tenant("stale-w");
        intermediate
            .tenant_last_access_time
            .insert(stale_key.clone(), 1);
        *intermediate.last_tenant.write() = Some(stale_key);

        let result = thread::scope(|scope| {
            child.version.fetch_add(1, Ordering::Relaxed);
            fence(Ordering::Release);
            let full_ref = &full;
            let reader = scope.spawn(|| {
                if fused {
                    tree.match_and_insert_with(full_ref, |_| Some("stale-w"))
                } else {
                    tree.match_prefix_with_counts(full_ref)
                }
            });
            while Arc::strong_count(&child) < 3 {
                thread::yield_now();
            }
            intermediate.children.insert(p2_key, Arc::clone(&child));
            child.base.store(PAGE_SIZE, Ordering::Release);
            child.set_parent(&intermediate, p2_key);
            child.version.fetch_add(1, Ordering::Release);
            tree.root.children.insert(p1_key, Arc::clone(&intermediate));
            reader.join().unwrap()
        });
        assert_eq!(result.matched_token_count, full.len());
        assert_eq!(result.tenant.as_ref(), "stale-w");
        assert!(node_parent_is(&intermediate, &tree.root));
        assert!(node_parent_is(&child, &intermediate));
        assert!(!node_parent_is(&child, &tree.root));
    };

    make_split_case(false);
    make_split_case(true);
}

fn root_child_for(tree: &TokenTree, tokens: &[TokenId]) -> (TokenPageKey, NodeRef) {
    let key = page_key_of(tokens, PAGE_SIZE);
    let node = Arc::clone(
        tree.root
            .children
            .get(&key)
            .expect("inserted root child")
            .value(),
    );
    (key, node)
}

fn wait_until_detached(tree: &TokenTree, key: TokenPageKey, done: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !done.load(Ordering::Acquire) && Instant::now() < deadline {
        if !tree.root.children.contains_key(&key) {
            return true;
        }
        thread::yield_now();
    }
    !tree.root.children.contains_key(&key)
}

#[test]
fn evict_by_size_converges_after_concurrent_cold_inserts_mid_pass() {
    let tree = TokenTree::new();
    let initial: Vec<Vec<TokenId>> = (0..4u32).map(|i| make_tokens(1_000 + i * 100, 1)).collect();
    for tokens in &initial {
        tree.insert_tokens(tokens, "t0");
    }
    let (first_key, _) = root_child_for(&tree, &initial[0]);
    let (_, second_node) = root_child_for(&tree, &initial[1]);
    let max_size = 2 * PAGE_SIZE;
    let done = AtomicBool::new(false);

    let wave: Vec<Vec<TokenId>> = (0..10u32)
        .map(|i| make_tokens(10_000 + i * 100, 1))
        .collect();

    thread::scope(|scope| {
        let guard = second_node.write_lock().lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(max_size);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, first_key, &done),
            "evictor never evicted the oldest leaf"
        );
        for tokens in &wave {
            tree.insert_tokens(tokens, "t1");
        }
        drop(guard);
        evictor.join().unwrap();
    });

    assert!(
        tree.total_token_size() <= max_size,
        "total {} still exceeds max_size {max_size} after mid-pass cold inserts",
        tree.total_token_size()
    );
    let sum: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum);
    assert_eq!(tree.tenant_token_size(&tenant("t0")), 0);
    for tokens in &wave[..8] {
        assert_eq!(tree.match_prefix_with_counts(tokens).matched_token_count, 0);
    }
    for tokens in &wave[8..] {
        assert_eq!(
            tree.match_prefix_with_counts(tokens).matched_token_count,
            PAGE_SIZE
        );
    }
}

#[test]
fn evict_by_size_converges_after_concurrent_leaf_extensions_mid_pass() {
    let tree = TokenTree::new();
    let initial: Vec<Vec<TokenId>> = (0..4u32).map(|i| make_tokens(2_000 + i * 100, 1)).collect();
    for tokens in &initial {
        tree.insert_tokens(tokens, "t0");
    }
    let (first_key, _) = root_child_for(&tree, &initial[0]);
    let (_, second_node) = root_child_for(&tree, &initial[1]);
    let max_size = PAGE_SIZE;
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let guard = second_node.write_lock().lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(max_size);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, first_key, &done),
            "evictor never evicted the oldest leaf"
        );
        for (i, base) in initial[2..].iter().enumerate() {
            let mut extended = base.clone();
            extended.extend(make_tokens(50_000 + i as u32 * 100, 1));
            tree.insert_tokens(&extended, "t0");
        }
        drop(guard);
        evictor.join().unwrap();
    });

    assert!(
        tree.total_token_size() <= max_size,
        "total {} still exceeds max_size {max_size} after mid-pass leaf extensions",
        tree.total_token_size()
    );
    let sum: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum);
}

#[test]
fn evict_by_size_promotes_shared_parent_when_sibling_tenant_remains() {
    let tree = TokenTree::new();
    let mut px1 = make_tokens(1, 1);
    px1.extend(make_tokens(100, 1));
    let mut px2 = make_tokens(1, 1);
    px2.extend(make_tokens(150, 1));
    let mut py = make_tokens(1, 1);
    py.extend(make_tokens(200, 1));
    let q = make_tokens(300, 1);

    tree.insert_tokens(&px2, "t1");
    tree.insert_tokens(&px1, "t1");
    tree.insert_tokens(&px1, "t2");
    tree.insert_tokens(&py, "t3");
    tree.insert_tokens(&q, "t4");
    assert_eq!(tree.total_token_size(), 8 * PAGE_SIZE);

    tree.evict_tenant_by_size(5 * PAGE_SIZE);
    assert_eq!(tree.total_token_size(), 5 * PAGE_SIZE);
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "t1's shared parent should be promoted after both of its children evict"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert_eq!(tree.tenant_token_size(&tenant("t3")), 2 * PAGE_SIZE);
    assert_eq!(tree.tenant_token_size(&tenant("t4")), PAGE_SIZE);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.total_token_size(), 0);
    assert!(tree.root.children.is_empty());
}

#[test]
fn evict_by_size_converges_across_multiple_concurrent_insert_waves() {
    let tree = TokenTree::new();
    let wave0: Vec<Vec<TokenId>> = (0..4u32).map(|i| make_tokens(3_000 + i * 100, 1)).collect();
    let wave1: Vec<Vec<TokenId>> = (0..6u32)
        .map(|i| make_tokens(20_000 + i * 100, 1))
        .collect();
    let wave2: Vec<Vec<TokenId>> = (0..6u32)
        .map(|i| make_tokens(30_000 + i * 100, 1))
        .collect();
    for tokens in &wave0 {
        tree.insert_tokens(tokens, "t0");
    }
    let (w0_first_key, _) = root_child_for(&tree, &wave0[0]);
    let (_, w0_second_node) = root_child_for(&tree, &wave0[1]);
    let max_size = 2 * PAGE_SIZE;
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let w0_guard = w0_second_node.write_lock().lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(max_size);
            done.store(true, Ordering::Release);
        });
        assert!(wait_until_detached(&tree, w0_first_key, &done));
        for tokens in &wave1 {
            tree.insert_tokens(tokens, "t1");
        }
        let (w1_first_key, _) = root_child_for(&tree, &wave1[0]);
        let (_, w1_second_node) = root_child_for(&tree, &wave1[1]);
        let w1_guard = w1_second_node.write_lock().lock();
        drop(w0_guard);

        let reached_wave1 = wait_until_detached(&tree, w1_first_key, &done);
        if reached_wave1 {
            for tokens in &wave2 {
                tree.insert_tokens(tokens, "t2");
            }
        }
        drop(w1_guard);
        evictor.join().unwrap();
        assert!(
            reached_wave1,
            "evictor exited after wave 0 without re-scanning wave 1"
        );
    });

    assert!(
        tree.total_token_size() <= max_size,
        "total {} still exceeds max_size {max_size} after two concurrent insert waves",
        tree.total_token_size()
    );
    let sum: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum);
}

#[test]
fn evict_by_size_terminates_and_keeps_consistent_counts_under_concurrent_inserts() {
    let tree = TokenTree::new();
    let max_size = 32 * PAGE_SIZE;

    thread::scope(|scope| {
        let mut writers = Vec::new();
        let tree_ref = &tree;
        for writer_id in 0..4u32 {
            writers.push(scope.spawn(move || {
                for seq in 0..500u32 {
                    let base = (writer_id + 1) * 10_000_000 + seq * 200;
                    let tokens = make_tokens(base, 4);
                    let tenant_name = format!("worker-{}", (writer_id * 16 + seq % 16));
                    tree_ref.insert_tokens(&tokens, &tenant_name);
                    if seq % 8 == 0 {
                        thread::yield_now();
                    }
                }
            }));
        }
        let mut sweeps = 0usize;
        while writers.iter().any(|handle| !handle.is_finished()) {
            if tree.total_token_size() > max_size {
                tree.evict_tenant_by_size(if sweeps == 2 { 0 } else { max_size });
                sweeps += 1;
            } else {
                thread::yield_now();
            }
        }
        for handle in writers {
            handle.join().unwrap();
        }
    });

    let sum_before: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum_before);

    tree.evict_tenant_by_size(max_size);
    assert!(tree.total_token_size() <= max_size);
    let sum_after: usize = tree.get_tenant_token_counts().values().sum();
    assert_eq!(tree.total_token_size(), sum_after);
}

#[test]
fn evict_by_size_zero_count_cleanup_restores_root_on_delayed_credit() {
    let tree = TokenTree::new();
    let leaf1 = make_tokens(1_000, 1);
    let leaf2 = make_tokens(2_000, 1);
    tree.insert_tokens(&leaf1, "t0");

    let t0 = intern_tenant("t0");
    ensure_root_rows(
        &tree.root_tenants,
        &tree.root.tenant_last_access_time,
        &tree.tenant_token_count,
        &t0,
    );
    tree.evict_tenant_by_size(0);
    assert!(!tree.root.tenant_last_access_time.contains_key(&t0));
    assert!(!tree.root_tenants.contains(t0.slot()));

    tree.insert_from(
        (Resume::<()>::None, HashMap::default()),
        &leaf2,
        t0.clone(),
        next_timestamp(),
        false,
        PAGE_SIZE,
    );
    assert_eq!(tree.tenant_token_size(&tenant("t0")), PAGE_SIZE);
    assert_eq!(
        tree.match_prefix_with_counts(&leaf2).matched_token_count,
        PAGE_SIZE
    );
    assert_eq!(
        tree.match_prefix_with_counts(&[1, 2, 3]).tenant.as_ref(),
        "t0",
        "sub-page match must see tenant after zero-to-positive credit"
    );
    assert!(tree.root.tenant_last_access_time.contains_key(&t0));
    assert!(tree.root_tenants.contains(t0.slot()));

    tree.clear_root_row(&t0);
    assert!(!tree.root_tenants.contains(t0.slot()));
    tree.add_tenant_tokens(t0.clone(), PAGE_SIZE);
    assert!(
        !tree.root.tenant_last_access_time.contains_key(&t0)
            && !tree.root_tenants.contains(t0.slot()),
        "non-zero credit must not restore a cleared root row"
    );
    tree.sub_tenant_tokens(&tenant("t0"), PAGE_SIZE);

    tree.evict_tenant_by_size(0);
    tree.drop_count_at_zero(&tenant("t0"));
    assert!(!tree.tenant_token_count.contains_key(&t0));
    tree.insert_from(
        (Resume::<()>::None, HashMap::default()),
        &leaf2,
        t0.clone(),
        next_timestamp(),
        false,
        PAGE_SIZE,
    );
    assert_eq!(
        tree.match_prefix_with_counts(&[1, 2, 3]).tenant.as_ref(),
        "t0",
        "sub-page match must see tenant after vacant-to-positive credit"
    );
    assert!(tree.root_tenants.contains(t0.slot()));
}

#[test]
fn evict_by_size_overlapping_removal_promotes_lru_parent_over_newer_leaf() {
    for shared_y in [false, true] {
        let tree = TokenTree::new();
        let p = make_tokens(1, 1);
        let mut px = p.clone();
        px.extend(make_tokens(100, 1));
        let mut py = p.clone();
        py.extend(make_tokens(200, 1));
        let q = make_tokens(300, 1);

        tree.insert_tokens(&px, "t1");
        tree.insert_tokens(&py, "t1");
        tree.insert_tokens(&q, "t1");
        if shared_y {
            tree.insert_tokens(&py, "t2");
        }

        let (_, p_node) = root_child_for(&tree, &p);
        let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
        let y_key = page_key_of(&py[PAGE_SIZE..], PAGE_SIZE);
        let y_node = Arc::clone(p_node.children.get(&y_key).expect("child Y").value());
        let budget = if shared_y { 3 * PAGE_SIZE } else { PAGE_SIZE };
        let done = AtomicBool::new(false);

        thread::scope(|scope| {
            let guard = y_node.write_lock().lock();
            let evictor = scope.spawn(|| {
                tree.evict_tenant_by_size(budget);
                done.store(true, Ordering::Release);
            });
            let deadline = Instant::now() + Duration::from_secs(60);
            while !done.load(Ordering::Acquire) && Instant::now() < deadline {
                if !p_node.children.contains_key(&x_key) {
                    break;
                }
                thread::yield_now();
            }
            assert!(
                !p_node.children.contains_key(&x_key),
                "evictor never evicted X"
            );

            y_node.tenant_last_access_time.remove("t1");
            if !shared_y {
                tree.detach_empty_ancestors(&y_node);
            }
            tree.sub_tenant_tokens(&tenant("t1"), PAGE_SIZE);
            drop(guard);
            evictor.join().unwrap();
        });

        assert_eq!(tree.total_token_size(), budget);
        assert_eq!(
            tree.match_prefix_with_counts(&q).matched_token_count,
            PAGE_SIZE,
            "shared_y={shared_y}: newer leaf Q must survive when older parent P became a leaf"
        );
        assert_eq!(
            tree.tenant_token_size(&tenant("t1")),
            PAGE_SIZE,
            "shared_y={shared_y}: older parent P must be evicted for t1"
        );
        if shared_y {
            assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
        } else {
            assert_eq!(tree.match_prefix_with_counts(&p).matched_token_count, 0);
        }
    }
}

#[test]
fn evict_by_size_does_not_rescan_after_reaching_budget() {
    let tree = TokenTree::new();
    let initial: Vec<Vec<TokenId>> = (0..4u32).map(|i| make_tokens(4_000 + i * 100, 1)).collect();
    for tokens in &initial {
        tree.insert_tokens(tokens, "t0");
    }
    let late = make_tokens(9_000, 1);
    let mut passes = 0usize;

    tree.evict_tenant_by_size_inner(2 * PAGE_SIZE, || {
        passes += 1;
        if passes == 1 {
            tree.insert_tokens(&late, "t1");
        }
    });

    assert_eq!(
        passes, 1,
        "a pass that already reached max_size must not re-scan for post-loop inserts"
    );
    assert_eq!(
        tree.match_prefix_with_counts(&initial[2])
            .matched_token_count,
        PAGE_SIZE
    );
    assert_eq!(
        tree.match_prefix_with_counts(&late).matched_token_count,
        PAGE_SIZE
    );
}

#[test]
fn evict_tenant_promotes_shared_parent_when_sibling_tenant_remains() {
    let tree = TokenTree::new();
    let p = make_tokens(1, 1);
    let mut px = p.clone();
    px.extend(make_tokens(100, 1));
    let mut py = p.clone();
    py.extend(make_tokens(200, 1));

    tree.insert_tokens(&py, "t1");
    tree.insert_tokens(&px, "t1");
    tree.insert_tokens(&px, "t2");
    assert_eq!(tree.tenant_token_size(&tenant("t1")), 3 * PAGE_SIZE);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);

    tree.evict_tenant(&tenant("t1"), 0);
    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        0,
        "evict_tenant must promote t1's shared parent after removing t1 from shared child X"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
    assert_eq!(
        tree.match_prefix_with_counts(&px).matched_token_count,
        2 * PAGE_SIZE
    );
}

#[test]
fn remove_tenant_all_clears_root_row_restored_by_delayed_credit() {
    let tree = TokenTree::new();
    let leaf1 = make_tokens(60_000, 1);
    let leaf2 = make_tokens(61_000, 1);
    tree.insert_tokens(&leaf1, "t0");

    let t0 = intern_tenant("t0");
    tree.insert_from(
        (Resume::<()>::None, HashMap::default()),
        &leaf2,
        t0.clone(),
        next_timestamp(),
        false,
        PAGE_SIZE,
    );
    let (_, leaf2_node) = root_child_for(&tree, &leaf2);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let guard = leaf2_node.write_lock().lock();
        let purger = scope.spawn(|| {
            tree.remove_tenant_all(&tenant("t0"));
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if !tree.root.tenant_last_access_time.contains_key(&t0) {
                break;
            }
            thread::yield_now();
        }
        assert!(
            !tree.root.tenant_last_access_time.contains_key(&t0),
            "purge never cleared the initial root row"
        );

        tree.sub_tenant_tokens(&tenant("t0"), 2 * PAGE_SIZE);
        tree.add_tenant_tokens(t0.clone(), 2 * PAGE_SIZE);
        assert!(tree.root.tenant_last_access_time.contains_key(&t0));

        drop(guard);
        purger.join().unwrap();
    });

    assert_eq!(tree.tenant_token_size(&tenant("t0")), 0);
    assert!(
        !tree.root.tenant_last_access_time.contains_key(&t0),
        "purged tenant must not keep a restored root row after drop_count_at_zero"
    );
    assert!(!tree.root_tenants.contains(t0.slot()));
    assert_eq!(
        tree.match_prefix_with_counts(&[1, 2, 3]).tenant.as_ref(),
        "empty",
        "sub-page match must not return a purged tenant"
    );
}

#[test]
fn evict_by_size_does_not_exit_early_on_in_flight_credit_under_size_guard() {
    let tree = TokenTree::new();
    let t1 = intern_tenant("credit_t1");
    let t2_name = {
        let _hold = tree
            .tenant_token_count
            .entry(SizeKey::from(t1.clone()))
            .or_insert(0);
        (0..64)
            .map(|i| format!("credit_t2_{i}"))
            .find(|name| {
                matches!(
                    tree.tenant_token_count.try_get(name.as_str()),
                    dashmap::try_result::TryResult::Absent
                )
            })
            .expect("distinct size shard")
    };
    tree.tenant_token_count.remove(&t1);

    let p = make_tokens(70_000, 1);
    let mut q1 = p.clone();
    q1.extend(make_tokens(70_100, 1));
    let mut q2 = p.clone();
    q2.extend(make_tokens(70_200, 1));
    let mut q3 = p.clone();
    q3.extend(make_tokens(70_300, 1));
    let x = make_tokens(70_400, 1);
    tree.insert_tokens(&q1, &t2_name);
    tree.insert_tokens(&q2, &t2_name);
    tree.insert_tokens(&q3, &t2_name);

    let x_key = page_key_of(&x, PAGE_SIZE);
    let x_node = Arc::new(Node::new(&x, PAGE_SIZE));
    x_node.set_parent(&tree.root, x_key);
    x_node.touch_tenant(&t1, next_timestamp(), false);
    tree.root.children.insert(x_key, x_node);

    let max_size = 3 * PAGE_SIZE;
    let writer_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let root_guard = tree.root.tenant_last_access_time.entry(t1.clone());
        let writer = scope.spawn(|| {
            tree.add_tenant_tokens(t1.clone(), PAGE_SIZE);
            writer_done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !writer_done.load(Ordering::Acquire) && Instant::now() < deadline {
            if tree.total_token_size() == 5 * PAGE_SIZE {
                break;
            }
            thread::yield_now();
        }
        assert_eq!(
            tree.total_token_size(),
            5 * PAGE_SIZE,
            "writer never published global credit under the size guard"
        );
        assert!(
            matches!(
                tree.tenant_token_count.try_get(&t1),
                dashmap::try_result::TryResult::Locked
            ),
            "writer released size guard before restore_root_row unblocked"
        );

        let (ev_tx, ev_rx) = mpsc::channel();
        let tree_ref = &tree;
        let evictor = scope.spawn(move || {
            tree_ref.evict_tenant_by_size(max_size);
            let _ = ev_tx.send(());
        });
        let ev_ok = ev_rx.recv_timeout(Duration::from_secs(5)).is_ok();
        drop(root_guard);
        evictor.join().unwrap();
        writer.join().unwrap();
        assert!(
            ev_ok,
            "evictor blocked on t1 size row before reaching budget"
        );
    });

    assert!(
        tree.total_token_size() <= max_size,
        "total {} exceeds max_size {max_size} after in-flight credit completed",
        tree.total_token_size()
    );
    assert_eq!(
        tree.match_prefix_with_counts(&x).matched_token_count,
        PAGE_SIZE
    );
}

#[test]
fn evict_by_size_promotes_parent_when_shared_child_loses_tenant_mid_collection() {
    let tree = TokenTree::new();
    let p = make_tokens(80_000, 1);
    let mut px = p.clone();
    px.extend(make_tokens(80_100, 1));
    let mut py = p.clone();
    py.extend(make_tokens(80_200, 1));
    let q = make_tokens(80_300, 1);

    tree.insert_tokens(&py, "t1");
    tree.insert_tokens(&px, "t1");
    tree.insert_tokens(&q, "t1");
    tree.insert_tokens(&px, "t2");

    let (_, p_node) = root_child_for(&tree, &p);
    let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
    let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
    let budget = 3 * PAGE_SIZE;
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let x_children_guard = x_node.children.entry(0);
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(budget);
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if Arc::strong_count(&p_node) == 2 && Arc::strong_count(&x_node) == 3 {
                break;
            }
            thread::yield_now();
        }
        assert!(
            Arc::strong_count(&p_node) == 2 && Arc::strong_count(&x_node) == 3,
            "collector never paused between counting P's children and visiting X"
        );

        x_node.tenant_last_access_time.remove("t1");
        tree.sub_tenant_tokens(&tenant("t1"), PAGE_SIZE);
        drop(x_children_guard);
        evictor.join().unwrap();
    });

    assert_eq!(tree.total_token_size(), budget);
    assert_eq!(
        tree.match_prefix_with_counts(&q).matched_token_count,
        PAGE_SIZE,
        "newer leaf Q must survive when shared child X lost t1 mid-collection"
    );
    assert_eq!(tree.tenant_token_size(&tenant("t1")), PAGE_SIZE);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 2 * PAGE_SIZE);
}

#[test]
fn match_and_evict_do_not_resurrect_or_promote_detached_ancestor() {
    let tree = TokenTree::new();
    let sentinel = make_tokens(90_000, 1);
    let p = make_tokens(90_100, 1);
    let mut px = p.clone();
    px.extend(make_tokens(90_200, 1));
    let q1 = make_tokens(90_300, 1);
    let q2 = make_tokens(90_400, 1);

    tree.insert_tokens(&sentinel, "t0");
    tree.insert_tokens(&p, "t1");
    tree.insert_tokens(&px, "t1");
    let (sentinel_key, _) = root_child_for(&tree, &sentinel);
    let (_, p_node) = root_child_for(&tree, &p);
    let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
    let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
    let t1 = intern_tenant("t1");
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let p_hold = Arc::clone(&p_node);
        let x_guard = x_node.write_lock().lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(PAGE_SIZE);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, sentinel_key, &done),
            "evictor never evicted sentinel before blocking on X"
        );

        x_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&x_node);
        p_hold.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&p_hold);

        p_hold.touch_tenant(&t1, next_timestamp(), false);
        tree.insert_tokens(&q1, "t1");
        tree.insert_tokens(&q2, "t1");
        tree.sub_tenant_tokens(&tenant("t1"), 2 * PAGE_SIZE);

        drop(x_guard);
        evictor.join().unwrap();
    });

    assert_eq!(
        tree.tenant_token_size(&tenant("t1")),
        reachable_tokens(&tree, "t1"),
        "eviction must not debit live tokens by promoting a detached ancestor"
    );
    assert_eq!(tree.total_token_size(), PAGE_SIZE);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.total_token_size(), 0);
    let detached = make_tokens(90_500, 1);
    tree.insert_tokens(&detached, "t1");
    let (_, detached_node) = root_child_for(&tree, &detached);
    tree.evict_tenant_by_size(0);
    assert!(detached_node
        .touch_any_tenant(next_timestamp(), false)
        .is_none());
    assert!(detached_node.tenant_last_access_time.is_empty());
}

#[test]
fn evict_by_size_drains_remaining_candidates_when_detached_hits_pass_cap() {
    let tree = TokenTree::new();
    let count = TokenTree::MAX_EVICTION_PASSES;
    let mut sentinels = Vec::with_capacity(count);
    let mut parents: Vec<Option<NodeRef>> = Vec::with_capacity(count);
    let mut children: Vec<NodeRef> = Vec::with_capacity(count);

    for i in 0..count {
        let base = 100_000 + (i as u32) * 1_000;
        let sentinel = make_tokens(base, 1);
        let p = make_tokens(base + 100, 1);
        let mut px = p.clone();
        px.extend(make_tokens(base + 200, 1));
        tree.insert_tokens(&sentinel, "t1");
        tree.insert_tokens(&p, "t1");
        tree.insert_tokens(&px, "t1");

        let (sentinel_key, _) = root_child_for(&tree, &sentinel);
        let (_, p_node) = root_child_for(&tree, &p);
        let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
        let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
        sentinels.push(sentinel_key);
        parents.push(Some(p_node));
        children.push(x_node);
    }
    let q = make_tokens(200_000, 1);
    tree.insert_tokens(&q, "t1");
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let mut guard = Some(children[0].write_lock().lock());
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(0);
            done.store(true, Ordering::Release);
        });
        for i in 0..count {
            assert!(
                wait_until_detached(&tree, sentinels[i], &done),
                "evictor did not reach pass {i}"
            );
            let next_guard = (i + 1 < count).then(|| children[i + 1].write_lock().lock());
            let p_node = parents[i].take().expect("parent node");
            let x_node = &children[i];
            x_node.tenant_last_access_time.remove("t1");
            tree.detach_empty_ancestors(x_node);
            p_node.tenant_last_access_time.remove("t1");
            tree.detach_empty_ancestors(&p_node);
            tree.sub_tenant_tokens(&tenant("t1"), 2 * PAGE_SIZE);
            drop(p_node);
            assert!(
                x_node.parent.read().upgrade().is_none(),
                "parent P_{i} must be freed before unblocking X_{i}"
            );
            drop(guard);
            guard = next_guard;
        }
        evictor.join().unwrap();
    });

    assert_eq!(
        tree.total_token_size(),
        0,
        "final pass must drain remaining live candidates instead of leaving Q live"
    );
    assert_eq!(tree.match_prefix_with_counts(&q).matched_token_count, 0);
}

#[test]
fn evict_by_size_rescans_on_detached_when_pass_shrank_after_non_shrinking_streak() {
    let tree = TokenTree::new();
    let s1 = make_tokens(300_000, 1);
    let a1 = make_tokens(300_100, 1);
    let b1 = make_tokens(300_200, 1);
    tree.insert_tokens(&s1, "t0");
    tree.insert_tokens(&a1, "t0");
    tree.insert_tokens(&b1, "t0");
    let (s1_key, _) = root_child_for(&tree, &s1);
    let (_, a1_node) = root_child_for(&tree, &a1);

    let s2 = make_tokens(301_000, 1);
    let a2 = make_tokens(301_100, 1);
    let b2 = make_tokens(301_200, 1);
    let s3 = make_tokens(302_000, 1);
    let g = make_tokens(302_100, 1);
    let mut gp = g.clone();
    gp.extend(make_tokens(302_200, 1));
    let mut gpx = gp.clone();
    gpx.extend(make_tokens(302_300, 1));
    let q = make_tokens(302_400, 1);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let a1_guard = a1_node.write_lock().lock();
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(PAGE_SIZE);
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, s1_key, &done),
            "evictor did not reach pass 1"
        );
        tree.insert_tokens(&s2, "t0");
        tree.insert_tokens(&a2, "t0");
        tree.insert_tokens(&b2, "t0");
        let (s2_key, _) = root_child_for(&tree, &s2);
        let (_, a2_node) = root_child_for(&tree, &a2);
        let a2_guard = a2_node.write_lock().lock();
        drop(a1_guard);

        assert!(
            wait_until_detached(&tree, s2_key, &done),
            "evictor did not reach pass 2"
        );
        tree.insert_tokens(&s3, "t0");
        tree.insert_tokens(&g, "t1");
        tree.insert_tokens(&gp, "t1");
        tree.insert_tokens(&gpx, "t1");
        tree.insert_tokens(&q, "t1");
        let (s3_key, _) = root_child_for(&tree, &s3);
        let (_, g_node) = root_child_for(&tree, &g);
        let p_key = page_key_of(&gp[PAGE_SIZE..], PAGE_SIZE);
        let p_node = Arc::clone(g_node.children.get(&p_key).expect("child P").value());
        let x_key = page_key_of(&gpx[2 * PAGE_SIZE..], PAGE_SIZE);
        let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
        let x_guard = x_node.write_lock().lock();
        drop(a2_guard);

        assert!(
            wait_until_detached(&tree, s3_key, &done),
            "evictor did not reach pass 3"
        );
        x_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&x_node);
        p_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&p_node);
        tree.sub_tenant_tokens(&tenant("t1"), 2 * PAGE_SIZE);
        drop(p_node);
        assert!(
            x_node.parent.read().upgrade().is_none(),
            "parent P must be freed before unblocking X"
        );
        drop(x_guard);
        evictor.join().unwrap();
    });

    assert_eq!(tree.total_token_size(), PAGE_SIZE);
    assert_eq!(
        tree.match_prefix_with_counts(&q).matched_token_count,
        PAGE_SIZE,
        "newer leaf Q must survive when shrinking pass rescans on detached ancestor"
    );
    assert_eq!(
        tree.match_prefix_with_counts(&g).matched_token_count,
        0,
        "older ancestor G must be evicted ahead of newer leaf Q"
    );
}

#[test]
fn evict_by_size_detached_rescan_keeps_retry_across_post_break_insert() {
    let tree = TokenTree::new();
    let s1 = make_tokens(310_000, 1);
    let a1 = make_tokens(310_100, 1);
    let b1 = make_tokens(310_200, 1);
    tree.insert_tokens(&s1, "t0");
    tree.insert_tokens(&a1, "t0");
    tree.insert_tokens(&b1, "t0");
    let (s1_key, _) = root_child_for(&tree, &s1);
    let (_, a1_node) = root_child_for(&tree, &a1);

    let s2 = make_tokens(311_000, 1);
    let a2 = make_tokens(311_100, 1);
    let b2 = make_tokens(311_200, 1);
    let s3 = make_tokens(312_000, 1);
    let p = make_tokens(312_100, 1);
    let mut px = p.clone();
    px.extend(make_tokens(312_200, 1));
    let q = make_tokens(312_300, 1);
    let r1 = make_tokens(313_000, 1);
    let r2 = make_tokens(313_100, 1);
    let r3 = make_tokens(313_200, 1);
    let done = AtomicBool::new(false);

    thread::scope(|scope| {
        let a1_guard = a1_node.write_lock().lock();
        let evictor = scope.spawn(|| {
            let mut pass = 0usize;
            tree.evict_tenant_by_size_inner(0, || {
                pass += 1;
                if pass == 3 {
                    tree.insert_tokens(&r1, "t2");
                    tree.insert_tokens(&r2, "t2");
                    tree.insert_tokens(&r3, "t2");
                }
            });
            done.store(true, Ordering::Release);
        });
        assert!(
            wait_until_detached(&tree, s1_key, &done),
            "evictor did not reach pass 1"
        );
        tree.insert_tokens(&s2, "t0");
        tree.insert_tokens(&a2, "t0");
        tree.insert_tokens(&b2, "t0");
        let (s2_key, _) = root_child_for(&tree, &s2);
        let (_, a2_node) = root_child_for(&tree, &a2);
        let a2_guard = a2_node.write_lock().lock();
        drop(a1_guard);

        assert!(
            wait_until_detached(&tree, s2_key, &done),
            "evictor did not reach pass 2"
        );
        tree.insert_tokens(&s3, "t0");
        tree.insert_tokens(&p, "t1");
        tree.insert_tokens(&px, "t1");
        tree.insert_tokens(&q, "t1");
        let (s3_key, _) = root_child_for(&tree, &s3);
        let (_, p_node) = root_child_for(&tree, &p);
        let x_key = page_key_of(&px[PAGE_SIZE..], PAGE_SIZE);
        let x_node = Arc::clone(p_node.children.get(&x_key).expect("child X").value());
        let x_guard = x_node.write_lock().lock();
        drop(a2_guard);

        assert!(
            wait_until_detached(&tree, s3_key, &done),
            "evictor did not reach pass 3"
        );
        x_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&x_node);
        p_node.tenant_last_access_time.remove("t1");
        tree.detach_empty_ancestors(&p_node);
        tree.sub_tenant_tokens(&tenant("t1"), 2 * PAGE_SIZE);
        drop(p_node);
        assert!(
            x_node.parent.read().upgrade().is_none(),
            "parent P must be freed before unblocking X"
        );
        drop(x_guard);
        evictor.join().unwrap();
    });

    assert_eq!(
        tree.total_token_size(),
        0,
        "detached retry must run after pass 3 shrank despite post-break inserts"
    );
    assert_eq!(tree.match_prefix_with_counts(&q).matched_token_count, 0);
}

#[test]
fn evict_by_size_does_not_promote_unpublished_split_prefix() {
    let tree = TokenTree::new();
    let sentinel = make_tokens(320_000, 1);
    let p = make_tokens(320_100, 1);
    let mut px = p.clone();
    px.extend(make_tokens(320_200, 1));
    let y = make_tokens(320_300, 1);
    let mut py = p.clone();
    py.extend(&y);

    tree.insert_tokens(&sentinel, "t0");
    tree.insert_tokens(&px, "t1");
    tree.insert_tokens(&px, "t2");

    let (_, sentinel_node) = root_child_for(&tree, &sentinel);
    let (p_key, px_node) = root_child_for(&tree, &px);
    let t1 = intern_tenant("t1");
    let budget = 2 * PAGE_SIZE;
    let done = AtomicBool::new(false);
    let mut newly_attached = true;

    thread::scope(|scope| {
        let sentinel_guard = tree.tenant_token_count.get_mut("t0").expect("t0 size row");
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(budget);
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if sentinel_node.write_lock().try_lock().is_none() {
                break;
            }
            thread::yield_now();
        }
        let paused = sentinel_node.write_lock().try_lock().is_none();
        if !paused {
            drop(sentinel_guard);
            evictor.join().unwrap();
            panic!("evictor never paused on t0 size row while holding sentinel write_lock");
        }

        let mut root_entry = match tree.root.children.entry(p_key) {
            Entry::Occupied(entry) => entry,
            Entry::Vacant(_) => panic!("PX missing from root"),
        };
        let p_node = TokenTree::split_child(
            &tree.root,
            &px_node,
            px_node.tokens_slice(),
            p_key,
            PAGE_SIZE,
            PAGE_SIZE,
        );
        drop(sentinel_guard);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if !px_node.tenant_last_access_time.contains_key("t1")
                && tree.tenant_token_size(&tenant("t1")) <= PAGE_SIZE
            {
                break;
            }
            thread::yield_now();
        }
        assert!(
            !px_node.tenant_last_access_time.contains_key("t1")
                && tree.tenant_token_size(&tenant("t1")) <= PAGE_SIZE,
            "evictor never evicted PX:t1 before publication"
        );
        let waited = Instant::now() + Duration::from_millis(50);
        while p_node.tenant_last_access_time.contains_key("t1") && Instant::now() < waited {
            thread::yield_now();
        }

        let y_key = page_key_of(&y, PAGE_SIZE);
        let y_node = Arc::new(Node::new(&y, PAGE_SIZE));
        y_node.set_parent(&p_node, y_key);
        y_node.touch_tenant(&t1, next_timestamp(), false);
        p_node.children.insert(y_key, y_node);
        newly_attached = p_node.touch_tenant(&t1, next_timestamp(), false);
        tree.add_tenant_tokens(
            t1.clone(),
            PAGE_SIZE + if newly_attached { PAGE_SIZE } else { 0 },
        );
        root_entry.insert(Arc::clone(&p_node));
        drop(root_entry);
        evictor.join().unwrap();
    });

    assert!(
        !newly_attached,
        "eviction must not promote or strip an unpublished split prefix before publication"
    );
    assert_eq!(tree.total_token_size(), budget);
    assert_eq!(tree.tenant_token_size(&tenant("t2")), 0);
    assert_eq!(
        tree.match_prefix_with_counts(&py).matched_token_count,
        2 * PAGE_SIZE
    );
}

#[test]
fn evict_by_size_pins_witness_parents_against_address_reuse() {
    let tree = TokenTree::new();
    let roots = [
        make_tokens(330_000, 1),
        make_tokens(331_000, 1),
        make_tokens(332_000, 1),
    ];
    for r in &roots {
        tree.insert_tokens(r, "u");
    }
    let ordered: Vec<(TokenPageKey, NodeRef)> = tree
        .root
        .children
        .iter()
        .map(|entry| (*entry.key(), Arc::clone(entry.value())))
        .collect();
    assert_eq!(ordered.len(), 3);
    let root_tokens_for = |key: TokenPageKey| {
        roots
            .iter()
            .find(|r| page_key_of(r, PAGE_SIZE) == key)
            .expect("matching root tokens")
            .clone()
    };
    let mut ordered = ordered.into_iter();
    let (b_key, b_node) = ordered.next().expect("child B");
    let (m_key, m_node) = ordered.next().expect("child M");
    let (a_key, a_node) = ordered.next().expect("child A");
    let a_tok = root_tokens_for(a_key);
    let b_tok = root_tokens_for(b_key);
    let m_tok = root_tokens_for(m_key);

    let mut ax = a_tok.clone();
    ax.extend(make_tokens(333_000, 1));
    tree.insert_tokens(&ax, "t");
    a_node.tenant_last_access_time.remove("u");
    tree.sub_tenant_tokens(&tenant("u"), PAGE_SIZE);

    let mut mm1 = m_tok.clone();
    mm1.extend(make_tokens(333_500, 1));
    tree.insert_tokens(&mm1, "u");
    let m1_key = page_key_of(&mm1[PAGE_SIZE..], PAGE_SIZE);
    let m1_node = Arc::clone(m_node.children.get(&m1_key).expect("child M1").value());

    let c_tok = make_tokens(334_000, 1);
    let mut bcy = b_tok.clone();
    bcy.extend(&c_tok);
    bcy.extend(make_tokens(335_000, 1));
    tree.insert_tokens(&bcy, "u");
    let mut bc = b_tok.clone();
    bc.extend(&c_tok);

    let x_key = page_key_of(&ax[PAGE_SIZE..], PAGE_SIZE);
    let x_node = Arc::clone(a_node.children.get(&x_key).expect("child X").value());
    let a_ptr = Arc::as_ptr(&a_node) as usize;
    let a_weak = Arc::downgrade(&a_node);
    let done = AtomicBool::new(false);
    let mut pinned_weak_count = 0usize;
    let mut c_ptr = 0usize;

    thread::scope(|scope| {
        let m1_guard = m1_node.children.entry(0);
        let x_guard = x_node.children.entry(0);
        let evictor = scope.spawn(|| {
            tree.evict_tenant_by_size(PAGE_SIZE);
            done.store(true, Ordering::Release);
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if Arc::strong_count(&x_node) == 3 {
                break;
            }
            thread::yield_now();
        }
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if Arc::strong_count(&a_node) == 2 {
                break;
            }
            thread::yield_now();
        }
        assert!(
            Arc::strong_count(&x_node) == 3 && Arc::strong_count(&a_node) == 2,
            "collector never paused after recording A's witness and popping X"
        );

        x_node.tenant_last_access_time.remove("t");
        a_node.children.remove(&x_key);
        a_node.tenant_last_access_time.remove("t");
        tree.root.children.remove(&a_key);
        tree.sub_tenant_tokens(&tenant("t"), 2 * PAGE_SIZE);
        drop(x_guard);
        drop(x_node);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !done.load(Ordering::Acquire) && Instant::now() < deadline {
            if Arc::strong_count(&m1_node) == 3 && Arc::strong_count(&a_node) == 1 {
                break;
            }
            thread::yield_now();
        }
        assert_eq!(
            Arc::strong_count(&m1_node),
            3,
            "collector never reached M1 after dropping X"
        );
        assert_eq!(Arc::strong_count(&a_node), 1);

        pinned_weak_count = a_weak.weak_count();
        drop(a_weak);
        drop(a_node);

        tree.insert_tokens(&bc, "t");
        let c_key = page_key_of(&c_tok, PAGE_SIZE);
        let c_node = Arc::clone(b_node.children.get(&c_key).expect("split child C").value());
        c_ptr = Arc::as_ptr(&c_node) as usize;
        let y_key = page_key_of(&bcy[2 * PAGE_SIZE..], PAGE_SIZE);
        let y_node = Arc::clone(c_node.children.get(&y_key).expect("child Y").value());
        y_node.tenant_last_access_time.remove("u");
        c_node.tenant_last_access_time.remove("u");
        b_node.tenant_last_access_time.remove("u");
        m1_node.tenant_last_access_time.remove("u");
        m_node.children.remove(&m1_key);
        m_node.tenant_last_access_time.remove("u");
        tree.root.children.remove(&m_key);
        tree.sub_tenant_tokens(&tenant("u"), 5 * PAGE_SIZE);
        drop((y_node, c_node));
        drop(m1_guard);
        evictor.join().unwrap();
    });

    assert!(
        pinned_weak_count >= 2,
        "collector must retain a Weak<Node> for each keyed parent (weak_count={pinned_weak_count})"
    );
    assert_ne!(
        c_ptr, a_ptr,
        "split node C must not reuse a keyed parent address mid-collection"
    );
    assert_eq!(
        tree.total_token_size(),
        PAGE_SIZE,
        "recycled parent address must not suppress live leaf C:t"
    );
}

#[test]
fn seqlock_odd_version_retries_until_split_completes() {
    struct FinishOnDrop<'a>(&'a Node, bool);
    impl Drop for FinishOnDrop<'_> {
        fn drop(&mut self) {
            if self.1 {
                self.0.version.fetch_add(1, Ordering::Release);
            }
        }
    }
    let full = make_tokens(1, 2);
    let root = Arc::new(Node::new_root());
    let child = Arc::new(Node::new(&full, PAGE_SIZE));
    let key = page_key_of(&full, PAGE_SIZE);
    child.set_parent(&root, key);
    let root_ptr = Arc::as_ptr(&root) as usize;
    assert_eq!(child.snapshot_span(), (0, root_ptr));
    assert_eq!(child.token_len(), 2 * PAGE_SIZE);
    assert_eq!(child.tokens_slice(), &full[..]);

    let intermediate = Arc::new(Node::new(&full[..PAGE_SIZE], PAGE_SIZE));
    let inter_ptr = Arc::as_ptr(&intermediate) as usize;
    let retries = Arc::new(AtomicUsize::new(0));
    let finished = AtomicBool::new(false);

    child.version.fetch_add(1, Ordering::Relaxed);
    fence(Ordering::Release);
    child.base.store(PAGE_SIZE, Ordering::Release);
    child.parent_ptr.store(0, Ordering::Release);

    let snap = thread::scope(|scope| {
        let mut release = FinishOnDrop(&child, true);
        let retries_reader = Arc::clone(&retries);
        let reader = scope.spawn(|| {
            with_on_snapshot_retry_hook(
                move || {
                    retries_reader.fetch_add(1, Ordering::Release);
                },
                || {
                    let res = child.snapshot_span();
                    finished.store(true, Ordering::Release);
                    res
                },
            )
        });
        while retries.load(Ordering::Acquire) < 65 {
            assert!(!finished.load(Ordering::Acquire));
            thread::yield_now();
        }
        assert!(!finished.load(Ordering::Acquire));
        child.set_parent(&intermediate, page_key_of(&full[PAGE_SIZE..], PAGE_SIZE));
        child.version.fetch_add(1, Ordering::Release);
        release.1 = false;
        reader.join().unwrap()
    });

    assert!(retries.load(Ordering::Acquire) >= 65);
    assert_eq!(snap, (PAGE_SIZE, inter_ptr));
    assert_eq!(child.version.load(Ordering::Acquire), 2);
    assert_eq!(child.snapshot_span(), (PAGE_SIZE, inter_ptr));
    assert_eq!(child.token_len(), PAGE_SIZE);
    assert_eq!(child.tokens_slice(), &full[PAGE_SIZE..]);
}

#[test]
fn repeated_splits_advance_base_and_preserve_slices_and_counts() {
    let tree = TokenTree::new();
    let full = make_tokens(1, 4);
    let full_hash = crate::hash_token_path(&full);
    tree.insert_tokens_with_hash(&full, "t1", full_hash);
    let leaf = Arc::clone(
        tree.root
            .children
            .get(&page_key_of(&full, PAGE_SIZE))
            .unwrap()
            .value(),
    );
    assert_eq!(leaf.token_len(), 4 * PAGE_SIZE);
    assert_eq!(leaf.version.load(Ordering::Relaxed), 0);

    for (pages, name) in [(1usize, "t2"), (2, "t3"), (3, "t4")] {
        tree.insert_tokens(&full[..pages * PAGE_SIZE], name);
    }

    assert_eq!(leaf.base.load(Ordering::Acquire), 3 * PAGE_SIZE);
    assert_eq!(leaf.token_len(), PAGE_SIZE);
    assert_eq!(leaf.version.load(Ordering::Acquire), 6);
    assert_eq!(leaf.tokens_slice(), &full[3 * PAGE_SIZE..]);

    let (rebuilt, tenants) = tree.entry_by_hash(full_hash).expect("hashed leaf live");
    assert_eq!(rebuilt, full);
    assert_eq!(tenants.len(), 1);
    assert_eq!(tenants[0].0.as_ref(), "t1");

    for pages in 1..=4 {
        let m = tree.match_prefix_with_counts(&full[..pages * PAGE_SIZE]);
        assert_eq!(m.matched_token_count, pages * PAGE_SIZE);
        let f = tree.match_and_insert_with(&full[..pages * PAGE_SIZE], |_| Some("t1"));
        assert_eq!(f.matched_token_count, pages * PAGE_SIZE);
    }

    let entries: Vec<Vec<TokenId>> = tree.iter_entries().map(|(p, _)| p).collect();
    assert_eq!(entries.len(), 5);
    assert!(entries.contains(&full));
    for (pages, name) in [(4usize, "t1"), (1, "t2"), (2, "t3"), (3, "t4")] {
        let tid = tenant(name);
        assert_eq!(tree.tenant_token_size(&tid), pages * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, name), pages * PAGE_SIZE);
    }
    for name in ["t1", "t2", "t3", "t4"] {
        tree.remove_tenant_all(&tenant(name));
    }
    assert_eq!(tree.total_token_size(), 0);
    assert!(tree.root.children.is_empty());
}

#[test]
fn concurrent_seqlock_reads_beside_splits_and_removals() {
    struct SetOnDrop<'a>(&'a AtomicBool);
    impl Drop for SetOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let tree = Arc::new(TokenTree::new());
    let prompts: Vec<Vec<TokenId>> = (0..16u32).map(|g| make_tokens(g * 1000 + 1, 4)).collect();
    let hashes: Vec<u64> = prompts.iter().map(|p| crate::hash_token_path(p)).collect();
    let tenants: Vec<String> = (0..4).map(|i| format!("seq-w{i}")).collect();

    // Phase 1: concurrent lock-free reads + fused inserts beside splits (no removals).
    let done = AtomicBool::new(false);
    let barrier = std::sync::Barrier::new(9);
    thread::scope(|scope| {
        let _stop = SetOnDrop(&done);
        for r in 0..8usize {
            let (tree, prompts, hashes, tenants, done, barrier) =
                (&tree, &prompts, &hashes, &tenants, &done, &barrier);
            scope.spawn(move || {
                barrier.wait();
                let mut i = r;
                while !done.load(Ordering::Acquire) {
                    let p = &prompts[i % prompts.len()];
                    let m = tree.match_prefix_with_counts(p);
                    assert_eq!(m.matched_token_count % PAGE_SIZE, 0);
                    assert!(m.matched_token_count <= p.len());
                    let t_name = &tenants[(i + r) % tenants.len()];
                    let f = tree.match_and_insert_with(p, |_| Some(t_name.as_str()));
                    assert_eq!(f.matched_token_count % PAGE_SIZE, 0);
                    assert!(f.matched_token_count <= p.len());
                    if i % 8 == 0 {
                        if let Some((path, _)) = tree.entry_by_hash(hashes[i % hashes.len()]) {
                            assert_eq!(path, *p);
                        }
                    }
                    if i % 32 == 0 {
                        for (path, _) in tree.iter_entries() {
                            assert_eq!(path.len() % PAGE_SIZE, 0);
                        }
                    }
                    i += 1;
                }
            });
        }
        barrier.wait();
        for round in 0..16usize {
            for (g, p) in prompts.iter().enumerate() {
                let t0 = &tenants[round % tenants.len()];
                let t1 = &tenants[(round + 1) % tenants.len()];
                tree.insert_tokens_with_hash(p, t0, hashes[g]);
                for pages in [3, 2, 1] {
                    tree.insert_tokens(&p[..pages * PAGE_SIZE], t1);
                }
            }
        }
    });

    // Phase 2: fresh multi-page paths undergoing real splits and last-owner suffix removals while
    // both matchers run concurrently.
    let tree2 = Arc::new(TokenTree::new());
    let p2_prompts: Vec<Vec<TokenId>> = (0..32u32)
        .map(|g| make_tokens(50_000 + g * 1000, 4))
        .collect();
    let p2_hashes: Vec<u64> = p2_prompts
        .iter()
        .map(|p| crate::hash_token_path(p))
        .collect();
    let s_owners: Vec<String> = (0..4).map(|k| format!("p2-suffix-{k}")).collect();
    for (g, p) in p2_prompts.iter().enumerate() {
        tree2.insert_tokens_with_hash(p, &s_owners[g % s_owners.len()], p2_hashes[g]);
        let root_child = tree2.root.children.get(&page_key_of(p, PAGE_SIZE)).unwrap();
        assert_eq!(root_child.value().token_len(), 4 * PAGE_SIZE);
    }

    let done2 = AtomicBool::new(false);
    let barrier2 = std::sync::Barrier::new(9);
    thread::scope(|scope| {
        let _stop = SetOnDrop(&done2);
        for r in 0..8usize {
            let (tree2, p2_prompts, p2_hashes, done2, barrier2) =
                (&tree2, &p2_prompts, &p2_hashes, &done2, &barrier2);
            scope.spawn(move || {
                barrier2.wait();
                let mut i = r;
                while !done2.load(Ordering::Acquire) {
                    let g = i % p2_prompts.len();
                    let p = &p2_prompts[g];
                    let prefix = &p[..2 * PAGE_SIZE];
                    let mp = tree2.match_prefix_with_counts(prefix);
                    assert_eq!(mp.matched_token_count, 2 * PAGE_SIZE);
                    let mf = tree2.match_and_insert_with(prefix, |_| None);
                    assert_eq!(mf.matched_token_count, 2 * PAGE_SIZE);
                    let fm = tree2.match_prefix_with_counts(p);
                    assert!(fm.matched_token_count >= 2 * PAGE_SIZE);
                    assert!(fm.matched_token_count <= p.len());
                    assert_eq!(fm.matched_token_count % PAGE_SIZE, 0);
                    let ff = tree2.match_and_insert_with(p, |_| None);
                    assert!(ff.matched_token_count >= 2 * PAGE_SIZE);
                    assert!(ff.matched_token_count <= p.len());
                    assert_eq!(ff.matched_token_count % PAGE_SIZE, 0);
                    if i % 8 == 0 {
                        if let Some((path, _)) = tree2.entry_by_hash(p2_hashes[g]) {
                            assert_eq!(path, *p);
                        }
                    }
                    if i % 32 == 0 {
                        for (path, _) in tree2.iter_entries() {
                            assert_eq!(path.len() % PAGE_SIZE, 0);
                        }
                    }
                    i += 1;
                }
            });
        }
        barrier2.wait();
        for (k, owner) in s_owners.iter().enumerate() {
            for (g, p) in p2_prompts.iter().enumerate() {
                if g % s_owners.len() != k {
                    continue;
                }
                tree2.insert_tokens(&p[..2 * PAGE_SIZE], "p2-keep");
                tree2.insert_tokens(&p[..PAGE_SIZE], "p2-keep");
            }
            let purge = tenant(owner);
            if k % 2 == 0 {
                tree2.remove_tenant_all(&purge);
            } else {
                tree2.evict_tenant(&purge, 8 * 2 * PAGE_SIZE);
                tree2.remove_tenant_all(&purge);
            }
        }
    });

    for p in &p2_prompts {
        assert_eq!(
            tree2.match_prefix_with_counts(p).matched_token_count,
            2 * PAGE_SIZE
        );
        assert_eq!(
            tree2.match_and_insert_with(p, |_| None).matched_token_count,
            2 * PAGE_SIZE
        );
        let nodes = path_nodes(&tree2, &p[..2 * PAGE_SIZE]);
        assert_eq!(nodes.len(), 2);
        assert!(nodes[1].children.is_empty());
    }
    for owner in &s_owners {
        assert_eq!(tree2.tenant_token_size(&tenant(owner)), 0);
        assert_eq!(reachable_tokens(&tree2, owner), 0);
    }
    let expected_keep = p2_prompts.len() * 2 * PAGE_SIZE;
    assert_eq!(tree2.tenant_token_size(&tenant("p2-keep")), expected_keep);
    assert_eq!(reachable_tokens(&tree2, "p2-keep"), expected_keep);
    assert_eq!(tree2.total_token_size(), expected_keep);
    tree2.remove_tenant_all(&tenant("p2-keep"));
    assert_eq!(tree2.total_token_size(), 0);
    assert!(tree2.root.children.is_empty());

    let mut sum = 0;
    for name in &tenants {
        let tid = tenant(name);
        let counted = tree.tenant_token_size(&tid);
        assert_eq!(counted, reachable_tokens(&tree, name));
        sum += counted;
    }
    assert_eq!(tree.total_token_size(), sum);
    for name in &tenants {
        tree.remove_tenant_all(&tenant(name));
    }
    assert_eq!(tree.total_token_size(), 0);
    assert!(tree.root.children.is_empty());
}

#[test]
fn prefix_lookup_after_split_and_suffix_eviction_retries_without_resurrecting() {
    let full = make_tokens(88_000, 2);
    let prefix = &full[..PAGE_SIZE];
    let p1_key = page_key_of(&full, PAGE_SIZE);
    let p2_key = page_key_of(&full[PAGE_SIZE..], PAGE_SIZE);

    {
        let tree = TokenTree::new();
        let tail = make_tokens(99_000, 1);
        let mut extended = full.clone();
        extended.extend_from_slice(&tail);
        tree.insert_tokens(&full, "t1");
        tree.insert_tokens(&extended, "t1");
        let mut diverged = prefix.to_vec();
        diverged.extend_from_slice(&tail);
        assert_eq!(
            tree.match_prefix_with_counts(&diverged).matched_token_count,
            PAGE_SIZE
        );
        assert_eq!(
            tree.match_and_insert_with(&diverged, |_| None)
                .matched_token_count,
            PAGE_SIZE
        );
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::new());
        let a = intern_tenant(if fused {
            "no-resurrect-fused-a"
        } else {
            "no-resurrect-a"
        });
        let b = intern_tenant(if fused {
            "no-resurrect-fused-b"
        } else {
            "no-resurrect-b"
        });
        tree.insert_tokens(&full, a.as_ref());
        tree.insert_tokens(&full, b.as_ref());
        let child = Arc::clone(tree.root.children.get(&p1_key).unwrap().value());
        *child.last_tenant.write() = Some(TenantKey::clone(&a));

        let fired = Arc::new(AtomicUsize::new(0));
        let hook_fired = Arc::clone(&fired);
        let hook_child = Arc::clone(&child);
        let hook_a = TenantKey::clone(&a);
        let result = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_child.tenant_last_access_time.remove(&hook_a);
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&full, |_| None)
                } else {
                    tree.match_prefix_with_counts(&full)
                }
            },
        );
        assert_eq!(fired.load(Ordering::Acquire), 1);
        assert_eq!(result.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(result.tenant.as_ref(), b.as_ref());
        assert!(!child.tenant_last_access_time.contains_key(&a));
    }

    for (idx, (fused, query)) in [
        (false, prefix),
        (false, full.as_slice()),
        (true, prefix),
        (true, full.as_slice()),
    ]
    .into_iter()
    .enumerate()
    {
        let tree = Arc::new(TokenTree::new());
        let a = intern_tenant(&format!("split-evict-retry-{idx}"));
        tree.insert_tokens(&full, a.as_ref());
        let child = Arc::clone(tree.root.children.get(&p1_key).unwrap().value());
        *child.last_tenant.write() = Some(TenantKey::clone(&a));

        let intermediate = Arc::new(Node::new(prefix, PAGE_SIZE));
        intermediate.set_parent(&tree.root, p1_key);
        intermediate.touch_tenant(&a, 20, false);

        let fired = Arc::new(AtomicUsize::new(0));
        let hook_fired = Arc::clone(&fired);
        let hook_tree = Arc::clone(&tree);
        let hook_child = Arc::clone(&child);
        let hook_inter = Arc::clone(&intermediate);
        let hook_a = TenantKey::clone(&a);
        let result = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_child.version.fetch_add(1, Ordering::Relaxed);
                    fence(Ordering::Release);
                    hook_child.base.store(PAGE_SIZE, Ordering::Release);
                    hook_child.set_parent(&hook_inter, p2_key);
                    hook_child.version.fetch_add(1, Ordering::Release);
                    hook_tree
                        .root
                        .children
                        .insert(p1_key, Arc::clone(&hook_inter));
                    hook_child.tenant_last_access_time.remove(&hook_a);
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(query, |_| None)
                } else {
                    tree.match_prefix_with_counts(query)
                }
            },
        );
        assert_eq!(fired.load(Ordering::Acquire), 2);
        assert_eq!(result.matched_token_count, PAGE_SIZE);
        assert_eq!(result.tenant.as_ref(), a.as_ref());
        assert!(child.tenant_last_access_time.is_empty());
    }
}

#[test]
fn partial_hit_revalidates_parent_after_sampling_tenant_and_holders() {
    let p = make_tokens(91_000, 1);
    let q = make_tokens(92_000, 1);
    let r = make_tokens(93_000, 1);
    let s = make_tokens(94_000, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);
    let mut pr = p.clone();
    pr.extend_from_slice(&r);
    let mut ps = p.clone();
    ps.extend_from_slice(&s);

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&pq, "a");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let pq_hook = pq.clone();
        let pr_hook = pr.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&pr_hook, "b");
                    hook_tree.insert_tokens(&pq_hook, "c");
                    hook_tree.remove_tenant_all(&tenant("a"));
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pr, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pr)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(res.tenant.as_ref(), "b");
        assert_eq!(res.matched_tenants, vec![tenant("b")]);
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&pq, "a");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let pr_hook = pr.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&pr_hook, "b");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&ps, |_| None)
                } else {
                    tree.match_prefix_with_counts(&ps)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, PAGE_SIZE);
        assert!(res.matched_tenants.contains(&tenant("a")));
        assert!(res.matched_tenants.contains(&tenant("b")));
    }

    let mut pqr = pq.clone();
    pqr.extend_from_slice(&r);
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pqr, "a");
        let leaf = root_child_for(&tree, &p).1;
        let hits_before = leaf.hit_count.load(Ordering::Relaxed);
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_hook, "b");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(
            leaf.hit_count.load(Ordering::Relaxed),
            hits_before + 1,
            "rejected partial probe must not double-count LFU hits on split suffix"
        );
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pqr, "a");
        let leaf = root_child_for(&tree, &p).1;
        let hits_before = leaf.hit_count.load(Ordering::Relaxed);
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let pq_hook = pq.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&pq_hook, "b");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 2);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(
            leaf.hit_count.load(Ordering::Relaxed),
            hits_before,
            "rejected partial probe must not bump LFU hits on unmatched split suffix"
        );
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pq, "a");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_hook, "a");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 3);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(res.tenant.as_ref(), "a");
        assert_eq!(hit_counts(&path_nodes(&tree, &pq)), vec![3, 2]);
    }
}

#[test]
fn full_mru_hit_stamps_split_prefix_before_eviction() {
    let p = make_tokens(76_000, 1);
    let q = make_tokens(76_100, 1);
    let r = make_tokens(76_200, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Mru));
        tree.insert_tokens(&pq, "a");
        tree.insert_tokens(&r, "a");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_fired.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_hook, "b");
                    hook_tree.remove_tenant_all(&tenant("b"));
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert!(fired.load(Ordering::Acquire) >= 3);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
        tree.evict_tenant(&tenant("a"), PAGE_SIZE);
        assert_eq!(tree.tenant_token_size(&tenant("a")), PAGE_SIZE);
        assert_eq!(tree.match_prefix_with_counts(&p).matched_token_count, 0);
        assert_eq!(
            tree.match_prefix_with_counts(&r).matched_token_count,
            PAGE_SIZE
        );
    }
}

#[test]
fn attach_and_credit_serializes_with_concurrent_purge() {
    struct MarkDone<'a>(&'a AtomicBool);
    impl Drop for MarkDone<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let p = make_tokens(77_000, 1);
    let q = make_tokens(78_000, 1);
    let r = make_tokens(79_000, 1);
    let p_key = page_key_of(&p, PAGE_SIZE);
    let q_key = page_key_of(&q, PAGE_SIZE);
    let r_key = page_key_of(&r, PAGE_SIZE);

    for use_replay in [true, false] {
        let tree = TokenTree::new();
        let a_name = if use_replay { "replay-a" } else { "insert-a" };
        let b_name = if use_replay { "replay-b" } else { "insert-b" };
        let a_id = tenant(a_name);
        tree.insert_tokens(&p, a_name);
        tree.insert_tokens(&p, b_name);
        tree.insert_tokens(&q, b_name);
        let p_node = Arc::clone(tree.root.children.get(&p_key).unwrap().value());
        let q_node = Arc::clone(tree.root.children.get(&q_key).unwrap().value());
        assert!(p_node.tenant_last_access_time.contains_key(b_name));

        let writer_done = AtomicBool::new(false);
        let purger_done = AtomicBool::new(false);
        let (entered_tx, entered_rx) = mpsc::channel();
        thread::scope(|scope| {
            let size_guard = tree.tenant_token_count.get_mut(a_name).unwrap();
            let writer = scope.spawn(|| {
                let _done = MarkDone(&writer_done);
                if use_replay {
                    tree.match_and_insert(&q, a_name);
                } else {
                    tree.insert_tokens(&q, a_name);
                }
            });
            while !q_node.tenant_last_access_time.contains_key(a_name) {
                assert!(!writer_done.load(Ordering::Acquire));
                thread::yield_now();
            }
            assert!(q_node.write_lock().try_lock().is_none());

            let purger = scope.spawn(|| {
                let _done = MarkDone(&purger_done);
                let _ = entered_tx.send(());
                let taken_q = tree.remove_tenant_tokens(&q_node, a_id.as_ref(), Budget::Tenant(0));
                tree.detach_empty_ancestors(&q_node);
                let taken_p = tree.remove_tenant_tokens(&p_node, a_id.as_ref(), Budget::Tenant(0));
                tree.detach_empty_ancestors(&p_node);
                taken_p + taken_q
            });
            entered_rx.recv().unwrap();
            assert!(!purger_done.load(Ordering::Acquire));
            assert!(q_node.tenant_last_access_time.contains_key(a_name));

            drop(size_guard);
            writer.join().unwrap();
            let taken = purger.join().unwrap();
            assert_eq!(taken, 2 * PAGE_SIZE);
            tree.drop_count_at_zero(&a_id);
        });
        assert_eq!(tree.tenant_token_size(&a_id), 0);
        assert!(!tree.get_tenant_token_counts().contains_key(a_name));
        assert_eq!(tree.total_token_size(), 2 * PAGE_SIZE);
        assert!(!q_node.tenant_last_access_time.contains_key(a_name));
    }

    {
        let tree = Arc::new(TokenTree::new());
        let a_name = "vacant-a";
        let a_id = tenant(a_name);
        tree.insert_tokens(&p, a_name);
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        with_before_credit_hook(
            move || {
                hook_fired.fetch_add(1, Ordering::AcqRel);
                assert!(
                    matches!(
                        hook_tree.root.children.try_get(&r_key),
                        dashmap::try_result::TryResult::Locked
                    ),
                    "vacant insert must credit while holding the parent shard lock"
                );
            },
            || tree.insert_tokens(&r, a_name),
        );
        assert_eq!(fired.load(Ordering::Acquire), 1);
        assert_eq!(tree.tenant_token_size(&a_id), 2 * PAGE_SIZE);
        tree.remove_tenant_all(&a_id);
        assert_eq!(tree.tenant_token_size(&a_id), 0);
        assert!(!tree.get_tenant_token_counts().contains_key(a_name));
        assert_eq!(tree.total_token_size(), 0);
    }

    {
        let tree = TokenTree::with_policy(EvictionPolicy::Lfu);
        tree.insert_tokens(&p, "lfu-a");
        tree.insert_tokens(&p, "lfu-b");
        let node = Arc::clone(tree.root.children.get(&p_key).unwrap().value());
        let lfu_a = intern_tenant("lfu-a");
        let lfu_b = intern_tenant("lfu-b");
        *node.last_tenant.write() = Some(TenantKey::clone(&lfu_a));
        let ts_before = *node.tenant_last_access_time.get("lfu-b").unwrap();
        let hits_before = node.hit_count.load(Ordering::Relaxed);
        tree.match_and_insert(&p, "lfu-b");
        let ts_after = *node.tenant_last_access_time.get("lfu-b").unwrap();
        let hits_after = node.hit_count.load(Ordering::Relaxed);
        assert!(ts_after > ts_before);
        assert_eq!(hits_after, hits_before + 2);
        assert_eq!(tree.tenant_token_size(&tenant("lfu-b")), PAGE_SIZE);

        *node.last_tenant.write() = Some(TenantKey::clone(&lfu_a));
        tree.attach_and_credit(&node, &lfu_b, 15, 1);
        assert_eq!(node.last_tenant.read().as_ref(), Some(&lfu_a));
        tree.attach_and_credit(&node, &lfu_b, 16, 1);
        assert_eq!(node.last_tenant.read().as_ref(), Some(&lfu_b));
        let absent = intern_tenant("lfu-absent");
        assert!(!node.touch_existing(&absent, Some(16), 0));
        assert_eq!(node.last_tenant.read().as_ref(), Some(&lfu_b));

        let lru = TokenTree::new();
        lru.insert_tokens(&p, "lru-a");
        lru.insert_tokens(&p, "lru-b");
        lru.insert_tokens(&p, "lru-b");
        assert_eq!(
            root_child_for(&lru, &p).1.hit_count.load(Ordering::Relaxed),
            0
        );
    }

    {
        let tree = TokenTree::new();
        let a_id = tenant("stress-a");
        let b_id = tenant("stress-b");
        tree.insert_tokens(&q, "stress-b");
        for round in 0..200usize {
            let p_round = make_tokens(80_000 + round as u32 * 32, 1);
            tree.insert_tokens(&p_round, "stress-a");
            thread::scope(|scope| {
                scope.spawn(|| {
                    tree.match_and_insert(&q, "stress-a");
                });
                scope.spawn(|| {
                    tree.remove_tenant_all(&a_id);
                });
            });
            assert_eq!(
                tree.tenant_token_size(&a_id),
                reachable_tokens(&tree, "stress-a")
            );
            tree.remove_tenant_all(&a_id);
            assert_eq!(tree.tenant_token_size(&a_id), 0);
            assert!(!tree.get_tenant_token_counts().contains_key("stress-a"));
        }
        assert_eq!(tree.tenant_token_size(&b_id), PAGE_SIZE);
        assert_eq!(tree.total_token_size(), PAGE_SIZE);
    }
}

#[test]
fn insert_from_restarts_when_parent_detached_or_split_after_early_credit() {
    let p = make_tokens(66_000, 1);
    let q = make_tokens(67_000, 1);
    let r = make_tokens(68_000, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);
    let mut pqr = pq.clone();
    pqr.extend_from_slice(&r);

    {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&p, "owner-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.evict_tenant_by_size(0);
                    assert!(hook_tree.root.children.is_empty());
                    assert_eq!(hook_tree.total_token_size(), 0);
                }
            },
            || tree.insert_tokens(&pq, "owner-b"),
        );
        assert!(step.load(Ordering::Acquire) >= 3);
        assert_eq!(tree.tenant_token_size(&tenant("owner-a")), 0);
        assert_eq!(tree.tenant_token_size(&tenant("owner-b")), 2 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "owner-b"), 2 * PAGE_SIZE);
        assert_eq!(
            tree.match_prefix_with_counts(&pq).matched_token_count,
            2 * PAGE_SIZE
        );
        tree.remove_tenant_all(&tenant("owner-b"));
        assert_eq!(tree.total_token_size(), 0);
        assert!(tree.root.children.is_empty());
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&p, "owner-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let p_hook = p.clone();
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.evict_tenant_by_size(0);
                    assert!(hook_tree.root.children.is_empty());
                    hook_tree.insert_tokens(&p_hook, "owner-c");
                }
            },
            || tree.insert_tokens(&pq, "owner-b"),
        );
        assert!(step.load(Ordering::Acquire) >= 3);
        assert_eq!(hit_counts(&path_nodes(&tree, &pq)), vec![2, 1]);
        assert_eq!(tree.tenant_token_size(&tenant("owner-a")), 0);
        assert_eq!(tree.tenant_token_size(&tenant("owner-b")), 2 * PAGE_SIZE);
        assert_eq!(tree.tenant_token_size(&tenant("owner-c")), PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "owner-b"), 2 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "owner-c"), PAGE_SIZE);
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&p, "owner-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.evict_tenant(&tenant("owner-b"), 0);
                    assert_eq!(hook_tree.tenant_token_size(&tenant("owner-b")), 0);
                }
            },
            || tree.insert_tokens(&pq, "owner-b"),
        );
        assert!(step.load(Ordering::Acquire) >= 3);
        assert_eq!(hit_counts(&path_nodes(&tree, &pq)), vec![2, 1]);
        assert_eq!(tree.tenant_token_size(&tenant("owner-a")), PAGE_SIZE);
        assert_eq!(tree.tenant_token_size(&tenant("owner-b")), 2 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "owner-a"), PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "owner-b"), 2 * PAGE_SIZE);
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pq, "owner-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let p_hook = p.clone();
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.insert_tokens(&p_hook, "owner-c");
                    hook_tree.evict_tenant(&tenant("owner-b"), 0);
                    assert_eq!(hook_tree.tenant_token_size(&tenant("owner-b")), 0);
                }
            },
            || tree.insert_tokens(&pqr, "owner-b"),
        );
        assert!(step.load(Ordering::Acquire) >= 4);
        assert_eq!(hit_counts(&path_nodes(&tree, &pqr)), vec![3, 2, 1]);
        for (name, expected) in [
            ("owner-a", 2 * PAGE_SIZE),
            ("owner-b", 3 * PAGE_SIZE),
            ("owner-c", PAGE_SIZE),
        ] {
            assert_eq!(tree.tenant_token_size(&tenant(name)), expected);
            assert_eq!(reachable_tokens(&tree, name), expected);
        }
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&p, "resume-lfu-a");
        tree.insert_tokens(&pq, "resume-lfu-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.evict_tenant(&tenant("resume-lfu-b"), 0);
                    assert_eq!(hook_tree.tenant_token_size(&tenant("resume-lfu-b")), 0);
                }
            },
            || tree.match_and_insert(&pqr, "resume-lfu-b"),
        );
        assert!(step.load(Ordering::Acquire) >= 3);
        assert_eq!(hit_counts(&path_nodes(&tree, &pqr)), vec![4, 3, 1]);
        assert_eq!(
            tree.tenant_token_size(&tenant("resume-lfu-b")),
            3 * PAGE_SIZE
        );
        assert_eq!(reachable_tokens(&tree, "resume-lfu-b"), 3 * PAGE_SIZE);
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pq, "split-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let p_hook = p.clone();
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.insert_tokens(&p_hook, "split-c");
                }
            },
            || tree.insert_tokens(&pqr, "split-b"),
        );
        assert!(step.load(Ordering::Acquire) >= 3);
        let nodes = path_nodes(&tree, &pqr);
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].hit_count.load(Ordering::Relaxed), 3);
        assert_eq!(nodes[1].hit_count.load(Ordering::Relaxed), 2);
        assert_eq!(nodes[2].hit_count.load(Ordering::Relaxed), 1);
        for name in ["split-a", "split-b", "split-c"] {
            assert_eq!(
                tree.tenant_token_size(&tenant(name)),
                reachable_tokens(&tree, name)
            );
        }
        assert_eq!(
            tree.match_prefix_with_counts(&pqr).matched_token_count,
            3 * PAGE_SIZE
        );
    }

    {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&p, "resume-a");
        tree.insert_tokens(&pq, "resume-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.evict_tenant_by_size(0);
                    assert!(hook_tree.root.children.is_empty());
                }
            },
            || tree.match_and_insert(&pqr, "resume-b"),
        );
        assert!(step.load(Ordering::Acquire) >= 2);
        assert_eq!(tree.tenant_token_size(&tenant("resume-b")), 3 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "resume-b"), 3 * PAGE_SIZE);
        assert_eq!(
            tree.match_prefix_with_counts(&pqr).matched_token_count,
            3 * PAGE_SIZE
        );
        tree.remove_tenant_all(&tenant("resume-b"));
        assert_eq!(tree.total_token_size(), 0);
        assert!(tree.root.children.is_empty());
    }
}

#[test]
fn split_descending_prefixes_bounds_retained_token_buffers() {
    fn unique_buf_capacity(root: &NodeRef) -> (usize, usize) {
        let mut seen: HashMap<*const TokenId, usize> = HashMap::new();
        let mut stack = vec![Arc::clone(root)];
        while let Some(node) = stack.pop() {
            for entry in &node.children {
                let child = Arc::clone(entry.value());
                let slice = child.buf_slice();
                seen.insert(slice.as_ptr(), slice.len());
                stack.push(child);
            }
        }
        (seen.len(), seen.values().sum())
    }
    fn shared_arc(buf: &TokenBuf) -> &Arc<[TokenId]> {
        match buf {
            TokenBuf::Shared(arc, _) => arc,
            TokenBuf::Owned(..) => panic!("expected Shared TokenBuf"),
        }
    }

    let pages = 64usize;
    let full = make_tokens(1, pages);
    let full_hash = crate::hash_token_path(&full);
    let tree = TokenTree::new();
    tree.insert_tokens_with_hash(&full, "t1", full_hash);
    for p in (1..pages).rev() {
        tree.insert_tokens(&full[..p * PAGE_SIZE], "t2");
    }

    let (unique_bufs, retained_cap) = unique_buf_capacity(&tree.root);
    assert!(
        unique_bufs < pages,
        "expected shared buffers, got {unique_bufs}"
    );
    assert!(
        retained_cap < 2 * full.len(),
        "retained capacity {retained_cap} should stay below 2x {}",
        full.len()
    );
    let (rebuilt, _) = tree.entry_by_hash(full_hash).expect("hashed leaf live");
    assert_eq!(rebuilt, full);
    for p in 1..=pages {
        let prefix = &full[..p * PAGE_SIZE];
        assert_eq!(
            tree.match_prefix_with_counts(prefix).matched_token_count,
            prefix.len()
        );
        assert_eq!(
            tree.match_and_insert_with(prefix, |_| None)
                .matched_token_count,
            prefix.len()
        );
    }
    assert_eq!(tree.tenant_token_size(&tenant("t1")), full.len());
    assert_eq!(
        tree.tenant_token_size(&tenant("t2")),
        (pages - 1) * PAGE_SIZE
    );
    assert_eq!(reachable_tokens(&tree, "t1"), full.len());
    assert_eq!(reachable_tokens(&tree, "t2"), (pages - 1) * PAGE_SIZE);

    let tree_bal = TokenTree::new();
    tree_bal.insert_tokens_with_hash(&full, "t1", full_hash);
    let mut intervals = std::collections::VecDeque::from([(0usize, pages)]);
    while let Some((lo, hi)) = intervals.pop_front() {
        if hi - lo <= 1 {
            continue;
        }
        let mid = lo + (hi - lo) / 2;
        tree_bal.insert_tokens(&full[..mid * PAGE_SIZE], "t2");
        intervals.push_back((lo, mid));
        intervals.push_back((mid, hi));
    }
    let bal_nodes = path_nodes(&tree_bal, &full);
    assert_eq!(bal_nodes.len(), pages);
    assert!(bal_nodes.iter().all(|n| n.token_len() == PAGE_SIZE));
    let (bal_bufs, bal_cap) = unique_buf_capacity(&tree_bal.root);
    assert!(
        bal_bufs < pages,
        "expected shared buffers on balanced splits, got {bal_bufs}"
    );
    assert!(
        bal_cap <= 2 * full.len(),
        "balanced-split retained capacity {bal_cap} should stay <= 2x {}",
        full.len()
    );
    let (bal_rebuilt, _) = tree_bal.entry_by_hash(full_hash).expect("hashed leaf live");
    assert_eq!(bal_rebuilt, full);
    for p in 1..=pages {
        let prefix = &full[..p * PAGE_SIZE];
        assert_eq!(
            tree_bal
                .match_prefix_with_counts(prefix)
                .matched_token_count,
            prefix.len()
        );
        assert_eq!(
            tree_bal
                .match_and_insert_with(prefix, |_| None)
                .matched_token_count,
            prefix.len()
        );
    }
    assert_eq!(tree_bal.tenant_token_size(&tenant("t1")), full.len());
    assert_eq!(
        tree_bal.tenant_token_size(&tenant("t2")),
        (pages - 1) * PAGE_SIZE
    );
    assert_eq!(reachable_tokens(&tree_bal, "t1"), full.len());
    assert_eq!(reachable_tokens(&tree_bal, "t2"), (pages - 1) * PAGE_SIZE);

    assert!(matches!(
        Node::new(&make_tokens(99, 1), PAGE_SIZE).buf,
        TokenBuf::Owned(..)
    ));
    assert!(matches!(
        Node::new(&make_tokens(99, 4), PAGE_SIZE).buf,
        TokenBuf::Owned(..)
    ));
    assert!(matches!(
        Node::new(&make_tokens(99, 5), PAGE_SIZE).buf,
        TokenBuf::Shared(..)
    ));

    let four = make_tokens(10_000, 4);
    let tree_owned = TokenTree::new();
    tree_owned.insert_tokens(&four, "t1");
    {
        let leaf = tree_owned
            .root
            .children
            .get(&page_key_of(&four, PAGE_SIZE))
            .unwrap();
        assert!(matches!(leaf.value().buf, TokenBuf::Owned(..)));
    }
    for p in (1..4).rev() {
        tree_owned.insert_tokens(&four[..p * PAGE_SIZE], "t2");
    }
    let (_, owned_cap) = unique_buf_capacity(&tree_owned.root);
    assert!(
        owned_cap <= 2 * four.len(),
        "4-page owned splits retained {owned_cap} > 2x {}",
        four.len()
    );
    let owned_nodes = path_nodes(&tree_owned, &four);
    assert_eq!(owned_nodes.len(), 4);
    assert!(matches!(owned_nodes[0].buf, TokenBuf::Owned(..)));
    assert!(matches!(owned_nodes[1].buf, TokenBuf::Shared(..)));
    assert!(matches!(owned_nodes[2].buf, TokenBuf::Shared(..)));
    assert!(Arc::ptr_eq(
        shared_arc(&owned_nodes[1].buf),
        shared_arc(&owned_nodes[2].buf)
    ));
    assert!(matches!(owned_nodes[3].buf, TokenBuf::Owned(..)));

    let six = make_tokens(15_000, 6);
    let tree_share = TokenTree::new();
    tree_share.insert_tokens(&six, "t1");
    let leaf_share = Arc::clone(
        tree_share
            .root
            .children
            .get(&page_key_of(&six, PAGE_SIZE))
            .unwrap()
            .value(),
    );
    let orig_share_buf = Arc::clone(shared_arc(&leaf_share.buf));
    tree_share.insert_tokens(&six[..4 * PAGE_SIZE], "t2");
    let prefix_share = Arc::clone(
        tree_share
            .root
            .children
            .get(&page_key_of(&six, PAGE_SIZE))
            .unwrap()
            .value(),
    );
    assert!(Arc::ptr_eq(shared_arc(&prefix_share.buf), &orig_share_buf));
    assert_eq!(prefix_share.base.load(Ordering::Acquire), 0);
    assert_eq!(prefix_share.end, 4 * PAGE_SIZE);
    assert_eq!(prefix_share.token_len(), 4 * PAGE_SIZE);
    assert_eq!(prefix_share.tokens_slice(), &six[..4 * PAGE_SIZE]);
    assert_eq!(leaf_share.base.load(Ordering::Acquire), 4 * PAGE_SIZE);
    assert_eq!(leaf_share.end, 6 * PAGE_SIZE);

    let tree_half = TokenTree::new();
    tree_half.insert_tokens(&six, "t1");
    tree_half.insert_tokens(&six[..3 * PAGE_SIZE], "t2");
    {
        let prefix = tree_half
            .root
            .children
            .get(&page_key_of(&six, PAGE_SIZE))
            .unwrap();
        let leaf = prefix
            .value()
            .children
            .get(&page_key_of(&six[3 * PAGE_SIZE..], PAGE_SIZE))
            .unwrap();
        assert!(Arc::ptr_eq(
            shared_arc(&prefix.value().buf),
            shared_arc(&leaf.value().buf)
        ));
        assert_eq!(prefix.value().base.load(Ordering::Acquire), 0);
        assert_eq!(prefix.value().end, 3 * PAGE_SIZE);
        assert_eq!(prefix.value().tokens_slice(), &six[..3 * PAGE_SIZE]);
        assert_eq!(leaf.value().base.load(Ordering::Acquire), 3 * PAGE_SIZE);
        assert_eq!(leaf.value().end, 6 * PAGE_SIZE);
    }

    let five = make_tokens(20_000, 5);
    let tree_below_half = TokenTree::new();
    tree_below_half.insert_tokens(&five, "t1");
    let orig_below_weak = {
        let leaf = tree_below_half
            .root
            .children
            .get(&page_key_of(&five, PAGE_SIZE))
            .unwrap();
        Arc::downgrade(shared_arc(&leaf.value().buf))
    };
    tree_below_half.insert_tokens(&five[..2 * PAGE_SIZE], "t2");
    {
        let prefix = tree_below_half
            .root
            .children
            .get(&page_key_of(&five, PAGE_SIZE))
            .unwrap();
        let leaf = prefix
            .value()
            .children
            .get(&page_key_of(&five[2 * PAGE_SIZE..], PAGE_SIZE))
            .unwrap();
        assert!(!Arc::ptr_eq(
            shared_arc(&prefix.value().buf),
            shared_arc(&leaf.value().buf)
        ));
        assert_eq!(prefix.value().buf_slice().len(), 2 * PAGE_SIZE);
        assert_eq!(prefix.value().end, 2 * PAGE_SIZE);
        assert_eq!(prefix.value().tokens_slice(), &five[..2 * PAGE_SIZE]);
    }
    tree_below_half.remove_tenant_all(&tenant("t1"));
    assert_eq!(orig_below_weak.strong_count(), 0);
    assert_eq!(
        unique_buf_capacity(&tree_below_half.root),
        (1, 2 * PAGE_SIZE)
    );

    let tree_small = TokenTree::new();
    tree_small.insert_tokens(&full, "t1");
    let orig_small_weak = {
        let leaf = tree_small
            .root
            .children
            .get(&page_key_of(&full, PAGE_SIZE))
            .unwrap();
        Arc::downgrade(shared_arc(&leaf.value().buf))
    };
    tree_small.insert_tokens(&full[..PAGE_SIZE], "t2");
    {
        let prefix = tree_small
            .root
            .children
            .get(&page_key_of(&full, PAGE_SIZE))
            .unwrap();
        assert!(matches!(prefix.value().buf, TokenBuf::Owned(..)));
    }
    tree_small.remove_tenant_all(&tenant("t1"));
    assert_eq!(orig_small_weak.strong_count(), 0);
    assert_eq!(unique_buf_capacity(&tree_small.root), (1, PAGE_SIZE));
    assert_eq!(
        tree_small
            .match_prefix_with_counts(&full)
            .matched_token_count,
        PAGE_SIZE
    );

    let tree_mid = TokenTree::new();
    tree_mid.insert_tokens(&five, "t1");
    tree_mid.insert_tokens(&five[..2 * PAGE_SIZE], "t2");
    tree_mid.insert_tokens(&five[..3 * PAGE_SIZE], "t3");
    let p2 = Arc::clone(
        tree_mid
            .root
            .children
            .get(&page_key_of(&five, PAGE_SIZE))
            .unwrap()
            .value(),
    );
    let mid = Arc::clone(
        p2.children
            .get(&page_key_of(&five[2 * PAGE_SIZE..], PAGE_SIZE))
            .unwrap()
            .value(),
    );
    let tail = Arc::clone(
        mid.children
            .get(&page_key_of(&five[3 * PAGE_SIZE..], PAGE_SIZE))
            .unwrap()
            .value(),
    );
    assert!(!Arc::ptr_eq(shared_arc(&p2.buf), shared_arc(&tail.buf)));
    assert!(Arc::ptr_eq(shared_arc(&mid.buf), shared_arc(&tail.buf)));
    assert_eq!(mid.base.load(Ordering::Acquire), 2 * PAGE_SIZE);
    assert_eq!(mid.end, 3 * PAGE_SIZE);
    assert_eq!(mid.token_len(), PAGE_SIZE);
    assert_eq!(mid.tokens_slice(), &five[2 * PAGE_SIZE..3 * PAGE_SIZE]);
    assert_eq!(
        tree_mid.match_prefix_with_counts(&five).matched_token_count,
        five.len()
    );
    assert_eq!(
        tree_mid
            .match_and_insert_with(&five[..3 * PAGE_SIZE], |_| None)
            .matched_token_count,
        3 * PAGE_SIZE
    );

    let tree_purge = TokenTree::new();
    tree_purge.insert_tokens(&six, "t1");
    tree_purge.insert_tokens(&six[..2 * PAGE_SIZE], "t2");
    tree_purge.insert_tokens(&six[..3 * PAGE_SIZE], "t2");
    assert_eq!(unique_buf_capacity(&tree_purge.root), (2, 8 * PAGE_SIZE));
    tree_purge.remove_tenant_all(&tenant("t1"));
    let (purge_bufs, purge_cap) = unique_buf_capacity(&tree_purge.root);
    assert_eq!((purge_bufs, purge_cap), (2, 8 * PAGE_SIZE));
    assert!(purge_cap < 4 * (3 * PAGE_SIZE));
    assert_eq!(tree_purge.total_token_size(), 3 * PAGE_SIZE);
    assert_eq!(
        tree_purge
            .match_prefix_with_counts(&six)
            .matched_token_count,
        3 * PAGE_SIZE
    );
}

#[test]
fn insert_and_replay_reattach_prefix_when_evicted_mid_walk() {
    let p = make_tokens(70_000, 1);
    let q = make_tokens(71_000, 1);
    let r = make_tokens(72_000, 1);
    let s = make_tokens(73_000, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);
    let mut pqr = pq.clone();
    pqr.extend_from_slice(&r);
    let mut pqrs = pqr.clone();
    pqrs.extend_from_slice(&s);

    {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&p, "prefix-a");
        let p_key = page_key_of(&p, PAGE_SIZE);
        let p_node = Arc::clone(tree.root.children.get(&p_key).unwrap().value());
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let hook_p = Arc::clone(&p_node);
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.evict_tenant(&tenant("prefix-b"), 0);
                    assert_eq!(hook_tree.tenant_token_size(&tenant("prefix-b")), 0);
                    assert!(!hook_p.tenant_last_access_time.contains_key("prefix-b"));
                    assert!(hook_tree.root.children.contains_key(&p_key));
                }
            },
            || tree.insert_tokens(&pq, "prefix-b"),
        );
        assert!(step.load(Ordering::Acquire) >= 3);
        tree.remove_tenant_all(&tenant("prefix-a"));
        assert!(p_node.tenant_last_access_time.contains_key("prefix-b"));
        assert_eq!(tree.tenant_token_size(&tenant("prefix-b")), 2 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "prefix-b"), 2 * PAGE_SIZE);
        assert_eq!(
            tree.match_prefix_with_counts(&pq).matched_token_count,
            2 * PAGE_SIZE
        );
        assert_eq!(
            tree.match_and_insert_with(&pq, |_| None)
                .matched_token_count,
            2 * PAGE_SIZE
        );
    }

    {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&p, "rep-a");
        tree.insert_tokens(&pq, "rep-a");
        let p_key = page_key_of(&p, PAGE_SIZE);
        let p_node = Arc::clone(tree.root.children.get(&p_key).unwrap().value());
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let hook_p = Arc::clone(&p_node);
        with_before_replay_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.evict_tenant(&tenant("rep-b"), 0);
                    assert_eq!(hook_tree.tenant_token_size(&tenant("rep-b")), 0);
                    assert!(!hook_p.tenant_last_access_time.contains_key("rep-b"));
                }
            },
            || tree.match_and_insert(&pq, "rep-b"),
        );
        assert_eq!(step.load(Ordering::Acquire), 2);
        tree.remove_tenant_all(&tenant("rep-a"));
        assert!(p_node.tenant_last_access_time.contains_key("rep-b"));
        assert_eq!(tree.tenant_token_size(&tenant("rep-b")), 2 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "rep-b"), 2 * PAGE_SIZE);
        assert_eq!(
            tree.match_prefix_with_counts(&pq).matched_token_count,
            2 * PAGE_SIZE
        );
        assert_eq!(
            tree.match_and_insert_with(&pq, |_| None)
                .matched_token_count,
            2 * PAGE_SIZE
        );
        assert_eq!(
            tree.remove_tenant_tokens(&p_node, "rep-b", Budget::Tenant(0)),
            0
        );
        assert!(p_node.tenant_last_access_time.contains_key("rep-b"));
    }

    {
        let tree = TokenTree::new();
        for seq in [&p, &pq, &pqr, &pqrs] {
            tree.insert_tokens(seq, "deep-a");
            tree.insert_tokens(seq, "deep-b");
        }
        tree.remove_tenant_all(&tenant("deep-b"));
        assert_eq!(tree.tenant_token_size(&tenant("deep-b")), 0);
        assert_eq!(reachable_tokens(&tree, "deep-b"), 0);
        assert_eq!(tree.tenant_token_size(&tenant("deep-a")), 4 * PAGE_SIZE);
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&p, "lfu-rep-a");
        tree.insert_tokens(&pqr, "lfu-rep-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let pq_hook = pq.clone();
        with_before_replay_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.insert_tokens(&pq_hook, "lfu-rep-c");
                }
            },
            || tree.match_and_insert(&pqr, "lfu-rep-b"),
        );
        let nodes = path_nodes(&tree, &pqr);
        assert_eq!(nodes.len(), 3);
        assert_eq!(nodes[0].hit_count.load(Ordering::Relaxed), 5);
        assert_eq!(nodes[1].hit_count.load(Ordering::Relaxed), 4);
        assert_eq!(nodes[2].hit_count.load(Ordering::Relaxed), 3);
        for name in ["lfu-rep-a", "lfu-rep-b", "lfu-rep-c"] {
            assert_eq!(
                tree.tenant_token_size(&tenant(name)),
                reachable_tokens(&tree, name)
            );
        }
    }

    {
        let lru = TokenTree::new();
        lru.insert_tokens(&p, "held-lru");
        let steps = Arc::new(AtomicUsize::new(0));
        let hook_steps = Arc::clone(&steps);
        with_before_insert_step_hook(
            move || {
                hook_steps.fetch_add(1, Ordering::AcqRel);
            },
            || lru.match_and_insert(&pq, "held-lru"),
        );
        assert_eq!(steps.load(Ordering::Acquire), 0);
        let lru_nodes = path_nodes(&lru, &pq);
        assert_eq!(lru_nodes[0].hit_count.load(Ordering::Relaxed), 0);
        assert_eq!(lru_nodes[1].hit_count.load(Ordering::Relaxed), 0);

        let lfu = TokenTree::with_policy(EvictionPolicy::Lfu);
        lfu.insert_tokens(&p, "held-lfu");
        let lfu_steps = Arc::new(AtomicUsize::new(0));
        let hook_lfu = Arc::clone(&lfu_steps);
        with_before_insert_step_hook(
            move || {
                hook_lfu.fetch_add(1, Ordering::AcqRel);
            },
            || lfu.match_and_insert(&pq, "held-lfu"),
        );
        assert_eq!(lfu_steps.load(Ordering::Acquire), 0);
        let lfu_nodes = path_nodes(&lfu, &pq);
        assert_eq!(lfu_nodes[0].hit_count.load(Ordering::Relaxed), 3);
        assert_eq!(lfu_nodes[1].hit_count.load(Ordering::Relaxed), 1);
    }

    {
        let tree = TokenTree::new();
        for round in 0..100u32 {
            let rp = make_tokens(90_000 + round * 64, 1);
            let mut rpq = rp.clone();
            rpq.extend(make_tokens(90_000 + round * 64 + 32, 1));
            tree.insert_tokens(&rp, "race-a");
            thread::scope(|scope| {
                scope.spawn(|| tree.insert_tokens(&rpq, "race-b"));
                scope.spawn(|| tree.evict_tenant(&tenant("race-b"), 0));
            });
            tree.remove_tenant_all(&tenant("race-a"));
            let b_size = tree.tenant_token_size(&tenant("race-b"));
            assert_eq!(b_size, reachable_tokens(&tree, "race-b"));
            assert_eq!(
                tree.match_prefix_with_counts(&rpq).matched_token_count,
                b_size
            );
            tree.remove_tenant_all(&tenant("race-b"));
            assert!(tree.root.children.is_empty());
        }
    }
}

#[test]
fn evicted_hashed_insert_does_not_overwrite_live_replacement() {
    let p = make_tokens(74_000, 1);
    let mut pq = p.clone();
    pq.extend(make_tokens(75_000, 1));
    let h = crate::hash_token_path(&p);
    let h_pq = crate::hash_token_path(&pq);

    {
        let tree = Arc::new(TokenTree::new());
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        with_before_record_hash_hook(
            move || {
                hook_fired.fetch_add(1, Ordering::AcqRel);
                hook_tree.evict_tenant_by_size(0);
                assert!(hook_tree.root.children.is_empty());
                assert_eq!(hook_tree.total_token_size(), 0);
                hook_tree.match_and_insert_with_hash(&p_hook, Some(h), |_| Some("hash-t1"));
            },
            || tree.match_and_insert_with_hash(&p, Some(h), |_| Some("hash-t1")),
        );
        assert_eq!(fired.load(Ordering::Acquire), 1);
        let (got, tenants) = tree.entry_by_hash(h).expect("live replacement preserved");
        assert_eq!(got, p);
        assert_eq!(tenants.len(), 1);
        assert_eq!(tree.hashed_paths(), 1);
        assert_hashes_name_live_nodes(&tree);
        tree.match_and_insert_with_hash(&p, Some(h), |_| Some("hash-t1"));
        assert_eq!(tree.entry_by_hash(h).expect("still live").0, p);
    }

    {
        let tree = Arc::new(TokenTree::new());
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        with_before_record_hash_hook(
            move || {
                hook_fired.fetch_add(1, Ordering::AcqRel);
                hook_tree.evict_tenant_by_size(0);
                hook_tree.insert_tokens_with_hash_unless_named(&p_hook, "hash-t2", h);
            },
            || tree.insert_tokens_with_hash_unless_named(&p, "hash-t2", h),
        );
        assert_eq!(fired.load(Ordering::Acquire), 1);
        assert_eq!(tree.entry_by_hash(h).expect("live unless_named").0, p);
        assert_hashes_name_live_nodes(&tree);
    }

    {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&p, "hash-t3");
        let fired = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_fired = Arc::clone(&fired);
        let p_hook = p.clone();
        with_before_record_hash_hook(
            move || {
                hook_fired.fetch_add(1, Ordering::AcqRel);
                hook_tree.evict_tenant_by_size(0);
                hook_tree.insert_tokens_with_hash(&p_hook, "hash-t3", h);
            },
            || tree.match_and_insert_with_hash(&p, Some(h), |_| Some("hash-t3")),
        );
        assert_eq!(fired.load(Ordering::Acquire), 1);
        assert_eq!(tree.entry_by_hash(h).expect("live replay hash").0, p);
        assert_hashes_name_live_nodes(&tree);
    }

    {
        let tree = TokenTree::new();
        tree.insert_tokens(&p, "hash-2l");
        tree.insert_tokens_with_hash_unless_named(&pq, "hash-2l", h_pq);
        assert_eq!(
            tree.entry_by_hash(h_pq).expect("2-level unless_named").0,
            pq
        );
        let tree2 = TokenTree::new();
        tree2.insert_tokens(&p, "hash-2l");
        tree2.match_and_insert_with_hash(&pq, Some(h_pq), |_| Some("hash-2l"));
        assert_eq!(tree2.entry_by_hash(h_pq).expect("2-level newest").0, pq);
    }
}

#[test]
fn evict_tenant_retries_stale_candidates_and_forgets_hash() {
    let p = make_tokens(76_000, 1);
    let q = make_tokens(77_000, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);
    let h_p = crate::hash_token_path(&p);

    {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens_with_hash(&p, "ev-a", h_p);
        assert_eq!(tree.hashed_paths(), 1);
        let calls = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_calls = Arc::clone(&calls);
        let pq_hook = pq.clone();
        with_after_collect_leaves_hook(
            move || {
                if hook_calls.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&pq_hook, "ev-a");
                }
            },
            || tree.evict_tenant(&tenant("ev-a"), 0),
        );
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(tree.tenant_token_size(&tenant("ev-a")), 0);
        assert_eq!(tree.total_token_size(), 0);
        assert!(tree.root.children.is_empty());
        assert!(tree.entry_by_hash(h_p).is_none());
        assert_eq!(tree.hashed_paths(), 0);
    }

    {
        let tree = Arc::new(TokenTree::new());
        let r = make_tokens(78_000, 1);
        let s = make_tokens(79_000, 1);
        let mut p_ext = p.clone();
        p_ext.extend_from_slice(&q);
        tree.insert_tokens(&r, "ev-budget");
        tree.insert_tokens(&p, "ev-budget");
        let calls = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_calls = Arc::clone(&calls);
        let p_ext_hook = p_ext.clone();
        let s_hook = s.clone();
        with_after_collect_leaves_hook(
            move || {
                if hook_calls.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_ext_hook, "ev-budget");
                    hook_tree.insert_tokens(&s_hook, "ev-budget");
                }
            },
            || tree.evict_tenant(&tenant("ev-budget"), 0),
        );
        assert_eq!(calls.load(Ordering::Acquire), 2);
        assert_eq!(tree.tenant_token_size(&tenant("ev-budget")), 0);

        let tree2 = Arc::new(TokenTree::new());
        tree2.insert_tokens(&p, "ev-part");
        tree2.insert_tokens(&r, "ev-part");
        let calls2 = Arc::new(AtomicUsize::new(0));
        let ht2 = Arc::clone(&tree2);
        let hc2 = Arc::clone(&calls2);
        let mut rs = r.clone();
        rs.extend_from_slice(&s);
        let p_ext2 = p_ext.clone();
        with_after_collect_leaves_hook(
            move || {
                if hc2.fetch_add(1, Ordering::AcqRel) == 0 {
                    ht2.insert_tokens(&p_ext2, "ev-part");
                    ht2.insert_tokens(&rs, "ev-part");
                }
            },
            || tree2.evict_tenant(&tenant("ev-part"), PAGE_SIZE),
        );
        assert_eq!(calls2.load(Ordering::Acquire), 1);
        assert_eq!(tree2.tenant_token_size(&tenant("ev-part")), PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree2, "ev-part"), PAGE_SIZE);
    }

    for wave_pages in [2usize, 3] {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&p, "ev-stall");
        tree.insert_tokens(&make_tokens(80_500, 1), "ev-stall");
        let calls = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_calls = Arc::clone(&calls);
        with_after_collect_leaves_hook(
            move || {
                let n = hook_calls.fetch_add(1, Ordering::AcqRel) as u32;
                assert!(n < 64, "evict_tenant exceeded pass cap");
                hook_tree.insert_tokens(&make_tokens(81_000 + n * 64, wave_pages), "ev-stall");
            },
            || tree.evict_tenant(&tenant("ev-stall"), 0),
        );
        assert_eq!(
            calls.load(Ordering::Acquire),
            TokenTree::MAX_NON_SHRINKING_PASSES
        );
        assert_eq!(
            tree.tenant_token_size(&tenant("ev-stall")),
            reachable_tokens(&tree, "ev-stall")
        );
    }

    {
        let tree = Arc::new(TokenTree::new());
        let p2 = make_tokens(81_800, 2);
        let r1 = make_tokens(81_900, 1);
        tree.insert_tokens(&p2, "ev-eq");
        let p2_node = Arc::clone(
            tree.root
                .children
                .get(&page_key_of(&p2, PAGE_SIZE))
                .unwrap()
                .value(),
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_calls = Arc::clone(&calls);
        let r1_hook = r1.clone();
        with_after_collect_leaves_hook(
            move || {
                if hook_calls.fetch_add(1, Ordering::AcqRel) == 0 {
                    let removed =
                        hook_tree.remove_tenant_tokens(&p2_node, "ev-eq", Budget::Tenant(0));
                    assert_eq!(removed, 2 * PAGE_SIZE);
                    hook_tree.detach_empty_ancestors(&p2_node);
                    hook_tree.insert_tokens(&r1_hook, "ev-eq");
                }
            },
            || tree.evict_tenant(&tenant("ev-eq"), PAGE_SIZE),
        );
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(tree.tenant_token_size(&tenant("ev-eq")), PAGE_SIZE);
        assert_eq!(
            tree.match_prefix_with_counts(&r1).matched_token_count,
            PAGE_SIZE
        );
    }

    {
        let tree = Arc::new(TokenTree::new());
        let cap = TokenTree::MAX_EVICTION_PASSES;
        let wave0 = make_tokens(83_000, 2 * cap + 2);
        tree.insert_tokens(&wave0, "ev-cap");
        let (wave0_weak, buf_weak) = {
            let leaf = root_child_for(&tree, &wave0).1;
            let buf = match &leaf.buf {
                TokenBuf::Shared(arc, _) => Arc::downgrade(arc),
                TokenBuf::Owned(..) => panic!("expected Shared TokenBuf"),
            };
            (Arc::downgrade(&leaf), buf)
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_calls = Arc::clone(&calls);
        with_after_collect_leaves_hook(
            move || {
                let n = hook_calls.fetch_add(1, Ordering::AcqRel);
                if n == 1 {
                    assert_eq!(wave0_weak.strong_count(), 0);
                    assert_eq!(buf_weak.strong_count(), 0);
                }
                let next_pages = 2 * (cap - n);
                hook_tree.insert_tokens(
                    &make_tokens(150_000 + (n as u32) * 2_000, next_pages),
                    "ev-cap",
                );
            },
            || tree.evict_tenant(&tenant("ev-cap"), 0),
        );
        assert_eq!(calls.load(Ordering::Acquire), cap);
        assert_eq!(
            tree.tenant_token_size(&tenant("ev-cap")),
            reachable_tokens(&tree, "ev-cap")
        );
    }

    {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&p, "ev-empty");
        let p_node = Arc::clone(
            tree.root
                .children
                .get(&page_key_of(&p, PAGE_SIZE))
                .unwrap()
                .value(),
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_calls = Arc::clone(&calls);
        with_after_collect_leaves_hook(
            move || {
                if hook_calls.fetch_add(1, Ordering::AcqRel) == 0 {
                    p_node.tenant_last_access_time.remove("ev-empty");
                    hook_tree.detach_empty_ancestors(&p_node);
                }
            },
            || tree.evict_tenant(&tenant("ev-empty"), 0),
        );
        assert_eq!(
            calls.load(Ordering::Acquire),
            TokenTree::MAX_NON_SHRINKING_PASSES
        );
        assert!(tree.root.children.is_empty());
    }

    {
        let tree = Arc::new(TokenTree::new());
        let r = make_tokens(80_200, 1);
        let mut pqr = pq.clone();
        pqr.extend_from_slice(&r);
        tree.insert_tokens(&p, "ev-race");
        tree.insert_tokens(&pq, "ev-race");
        tree.insert_tokens(&pqr, "ev-race");
        let nodes = path_nodes(&tree, &pqr);
        assert_eq!(nodes.len(), 3);
        let (p_node, r_node) = (Arc::clone(&nodes[0]), Arc::clone(&nodes[2]));
        let before_calls = Arc::new(AtomicUsize::new(0));
        let after_calls = Arc::new(AtomicUsize::new(0));
        let bt = Arc::clone(&tree);
        let bc = Arc::clone(&before_calls);
        let at = Arc::clone(&tree);
        let ac = Arc::clone(&after_calls);
        with_before_collect_leaves_hook(
            move || {
                if bc.fetch_add(1, Ordering::AcqRel) == 1 {
                    let t = Arc::clone(&bt);
                    thread::scope(|s| {
                        s.spawn(move || t.evict_tenant(&tenant("ev-race"), PAGE_SIZE));
                    });
                    assert_eq!(bt.tenant_token_size(&tenant("ev-race")), PAGE_SIZE);
                }
            },
            || {
                with_after_collect_leaves_hook(
                    move || {
                        if ac.fetch_add(1, Ordering::AcqRel) == 0 {
                            let taken = at
                                .remove_tenant_and_cleanup(&r_node, &tenant("ev-race"), 0)
                                .0;
                            assert_eq!(taken, PAGE_SIZE);
                        }
                    },
                    || tree.evict_tenant(&tenant("ev-race"), PAGE_SIZE),
                );
            },
        );
        assert_eq!(before_calls.load(Ordering::Acquire), 2);
        assert_eq!(after_calls.load(Ordering::Acquire), 2);
        assert_eq!(tree.tenant_token_size(&tenant("ev-race")), PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "ev-race"), PAGE_SIZE);
        assert!(p_node.tenant_last_access_time.contains_key("ev-race"));
        assert_eq!(
            tree.match_prefix_with_counts(&pqr).matched_token_count,
            PAGE_SIZE
        );
    }
}

#[test]
fn tail_replay_preserves_newer_timestamp_and_counts_lfu_once() {
    let p = make_tokens(91_000, 1);
    let q = make_tokens(92_000, 1);
    let r = make_tokens(93_000, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);

    {
        let tree = TokenTree::new();
        tree.insert_tokens(&p, "t-lru");
        tree.insert_tokens(&r, "t-lru");
        tree.match_and_insert_with(&pq, |_| {
            tree.match_prefix_with_counts(&r);
            tree.match_prefix_with_counts(&p);
            Some("t-lru")
        });
        let p_node = path_nodes(&tree, &p).pop().unwrap();
        let r_node = path_nodes(&tree, &r).pop().unwrap();
        let p_ts = *p_node.tenant_last_access_time.get("t-lru").unwrap();
        let r_ts = *r_node.tenant_last_access_time.get("t-lru").unwrap();
        assert!(p_ts > r_ts);
        tree.evict_tenant(&tenant("t-lru"), PAGE_SIZE);
        assert_eq!(
            tree.match_prefix_with_counts(&p).matched_token_count,
            PAGE_SIZE
        );
        assert_eq!(tree.match_prefix_with_counts(&r).matched_token_count, 0);
        assert_eq!(
            tree.match_prefix_with_counts(&pq).matched_token_count,
            PAGE_SIZE
        );
    }

    {
        let tree = TokenTree::with_policy(EvictionPolicy::Lfu);
        tree.insert_tokens(&p, "t-lfu");
        tree.insert_tokens(&r, "t-lfu");
        tree.match_and_insert_with(&pq, |_| {
            tree.match_prefix_with_counts(&r);
            tree.match_prefix_with_counts(&p);
            Some("t-lfu")
        });
        let nodes = path_nodes(&tree, &pq);
        assert_eq!(nodes[0].hit_count.load(Ordering::Relaxed), 4);
        assert_eq!(nodes[1].hit_count.load(Ordering::Relaxed), 1);
    }

    {
        let tree = TokenTree::with_policy(EvictionPolicy::Lfu);
        tree.insert_tokens(&p, "t-other-a");
        tree.insert_tokens(&p, "t-other-b");
        tree.insert_tokens(&r, "t-other-b");
        let p_node = path_nodes(&tree, &p).pop().unwrap();
        let a_key = intern_tenant("t-other-a");
        *p_node.last_tenant.write() = Some(a_key);
        let in_select = Arc::new(AtomicBool::new(false));
        let steps = Arc::new(AtomicUsize::new(0));
        let hook_steps = Arc::clone(&steps);
        let hook_sel = Arc::clone(&in_select);
        with_before_insert_step_hook(
            move || {
                if !hook_sel.load(Ordering::Acquire) {
                    hook_steps.fetch_add(1, Ordering::AcqRel);
                }
            },
            || {
                tree.match_and_insert_with(&pq, |_| {
                    in_select.store(true, Ordering::Release);
                    tree.insert_tokens(&r, "t-other-b");
                    tree.insert_tokens(&p, "t-other-b");
                    in_select.store(false, Ordering::Release);
                    Some("t-other-b")
                })
            },
        );
        assert_eq!(steps.load(Ordering::Acquire), 0);
        let r_node = path_nodes(&tree, &r).pop().unwrap();
        let p_ts = *p_node.tenant_last_access_time.get("t-other-b").unwrap();
        let r_ts = *r_node.tenant_last_access_time.get("t-other-b").unwrap();
        assert!(p_ts > r_ts);
        assert_eq!(p_node.hit_count.load(Ordering::Relaxed), 5);
    }

    {
        let tree = TokenTree::new();
        tree.insert_tokens(&p, "t-no-restamp");
        let p_node = path_nodes(&tree, &p).pop().unwrap();
        tree.match_and_insert_with(&pq, |_| {
            *p_node
                .tenant_last_access_time
                .get_mut("t-no-restamp")
                .unwrap() = 0;
            Some("t-no-restamp")
        });
        assert_eq!(
            *p_node.tenant_last_access_time.get("t-no-restamp").unwrap(),
            0
        );

        let tree2 = TokenTree::new();
        tree2.insert_tokens(&p, "t-tail-a");
        tree2.insert_tokens(&p, "t-tail-b");
        let p2 = path_nodes(&tree2, &p).pop().unwrap();
        *p2.last_tenant.write() = Some(intern_tenant("t-tail-a"));
        let before = *p2.tenant_last_access_time.get("t-tail-b").unwrap();
        tree2.match_and_insert(&pq, "t-tail-b");
        assert!(*p2.tenant_last_access_time.get("t-tail-b").unwrap() > before);
    }

    {
        let tree = TokenTree::with_policy(EvictionPolicy::Lfu);
        let mut pqr = pq.clone();
        pqr.extend_from_slice(&r);
        tree.insert_tokens(&p, "t-2l");
        tree.insert_tokens(&pq, "t-2l");
        let steps = Arc::new(AtomicUsize::new(0));
        let hook_steps = Arc::clone(&steps);
        with_before_insert_step_hook(
            move || {
                hook_steps.fetch_add(1, Ordering::AcqRel);
            },
            || tree.match_and_insert(&pqr, "t-2l"),
        );
        assert_eq!(steps.load(Ordering::Acquire), 0);
        assert_eq!(hit_counts(&path_nodes(&tree, &pqr)), vec![4, 3, 1]);
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        let mut pqr = pq.clone();
        pqr.extend_from_slice(&r);
        let mut pqrs = pqr.clone();
        pqrs.extend(make_tokens(93_500, 1));
        tree.insert_tokens(&p, "t-fast-retry");
        tree.insert_tokens(&pqr, "t-fast-retry");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let pq_hook = pq.clone();
        with_before_replay_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.insert_tokens(&pq_hook, "t-fast-c");
                }
            },
            || tree.match_and_insert(&pqrs, "t-fast-retry"),
        );
        assert_eq!(hit_counts(&path_nodes(&tree, &pqrs)), vec![5, 4, 3, 1]);
    }
}

#[test]
fn remove_tenant_all_purges_shared_parent_with_many_other_siblings() {
    let tree = TokenTree::new();
    let parent = make_tokens(94_000, 1);
    tree.insert_tokens(&parent, "purge-b");
    tree.insert_tokens(&parent, "purge-a");
    let mut a_only_hashes = Vec::new();
    for i in 0..128u32 {
        let mut b_only = parent.clone();
        b_only.extend(make_tokens(95_000 + i * 32, 1));
        tree.insert_tokens(&b_only, "purge-b");

        let mut shared = parent.clone();
        shared.extend(make_tokens(110_000 + i * 32, 1));
        tree.insert_tokens(&shared, "purge-b");
        tree.insert_tokens(&shared, "purge-a");

        let mut a_only = parent.clone();
        a_only.extend(make_tokens(125_000 + i * 32, 1));
        let h = crate::hash_token_path(&a_only);
        tree.insert_tokens_with_hash(&a_only, "purge-a", h);
        a_only_hashes.push(h);
    }
    tree.remove_tenant_all(&tenant("purge-a"));
    assert_eq!(tree.tenant_token_size(&tenant("purge-a")), 0);
    assert_eq!(reachable_tokens(&tree, "purge-a"), 0);
    assert!(!tree.get_tenant_token_counts().contains_key("purge-a"));
    assert_eq!(
        tree.tenant_token_size(&tenant("purge-b")),
        (1 + 256) * PAGE_SIZE
    );
    assert_eq!(reachable_tokens(&tree, "purge-b"), (1 + 256) * PAGE_SIZE);
    for h in a_only_hashes {
        assert!(tree.entry_by_hash(h).is_none());
    }
    assert_eq!(tree.hashed_paths(), 0);
}

#[test]
fn evict_tenant_rechecks_live_size_across_split_credits() {
    let p = make_tokens(76_500, 1);
    let q = make_tokens(76_600, 1);
    let r = make_tokens(76_700, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);
    let mut pr = p.clone();
    pr.extend_from_slice(&r);

    let tree = Arc::new(TokenTree::new());
    tree.insert_tokens(&pq, "split-a");

    let (ready_tx, ready_rx) = mpsc::channel();
    let (entered_tx, entered_rx) = mpsc::channel();
    let credits = Arc::new(AtomicUsize::new(0));
    let collect_calls = Arc::new(AtomicUsize::new(0));

    thread::scope(|scope| {
        let evictor_tree = Arc::clone(&tree);
        let evictor_calls = Arc::clone(&collect_calls);
        let evictor = scope.spawn(move || {
            ready_rx.recv().expect("inserter paused between credits");
            with_before_collect_leaves_hook(
                move || {
                    if evictor_calls.fetch_add(1, Ordering::AcqRel) == 0 {
                        let _ = entered_tx.send(());
                    }
                },
                || evictor_tree.evict_tenant(&tenant("split-b"), 0),
            );
        });

        let hook_credits = Arc::clone(&credits);
        with_before_credit_hook(
            move || {
                if hook_credits.fetch_add(1, Ordering::AcqRel) == 1 {
                    ready_tx.send(()).expect("signal evictor");
                    entered_rx.recv().expect("evictor read initial size");
                }
            },
            || tree.insert_tokens(&pr, "split-b"),
        );

        evictor.join().unwrap();
    });

    assert_eq!(credits.load(Ordering::Acquire), 2);
    assert_eq!(collect_calls.load(Ordering::Acquire), 1);
    assert_eq!(tree.tenant_token_size(&tenant("split-b")), 0);
    assert_eq!(reachable_tokens(&tree, "split-b"), 0);
    assert_eq!(tree.tenant_token_size(&tenant("split-a")), 2 * PAGE_SIZE);
    assert_eq!(reachable_tokens(&tree, "split-a"), 2 * PAGE_SIZE);
    let m = tree.match_prefix_with_counts(&pr);
    assert_eq!(m.matched_token_count, PAGE_SIZE);
    assert_eq!(m.tenant.as_ref(), "split-a");
    assert_eq!(m.matched_tenants, vec![tenant("split-a")]);
}

#[test]
fn remove_tenant_all_drains_interleaved_splits_and_bounds_stalls() {
    {
        let tree = Arc::new(TokenTree::new());
        let prompt = make_tokens(96_000, 6);
        for pages in [2usize, 4, 6] {
            tree.insert_tokens(&prompt[..pages * PAGE_SIZE], "purge-split-a");
        }
        assert_eq!(path_nodes(&tree, &prompt).len(), 3);
        assert_eq!(
            tree.tenant_token_size(&tenant("purge-split-a")),
            6 * PAGE_SIZE
        );

        let pass = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_pass = Arc::clone(&pass);
        let hook_prompt = prompt.clone();
        with_before_purge_pass_hook(
            move || {
                let n = hook_pass.fetch_add(1, Ordering::AcqRel);
                if let Some(&pages) = [5usize, 3, 1].get(n) {
                    hook_tree.insert_tokens(&hook_prompt[..pages * PAGE_SIZE], "purge-split-b");
                }
            },
            || tree.remove_tenant_all(&tenant("purge-split-a")),
        );

        assert_eq!(pass.load(Ordering::Acquire), 4);
        assert_eq!(tree.tenant_token_size(&tenant("purge-split-a")), 0);
        assert_eq!(reachable_tokens(&tree, "purge-split-a"), 0);
        assert!(!tree.get_tenant_token_counts().contains_key("purge-split-a"));
        assert_eq!(
            tree.tenant_token_size(&tenant("purge-split-b")),
            5 * PAGE_SIZE
        );
        assert_eq!(reachable_tokens(&tree, "purge-split-b"), 5 * PAGE_SIZE);
        let m = tree.match_prefix_with_counts(&prompt);
        assert_eq!(m.matched_token_count, 5 * PAGE_SIZE);
        assert_eq!(m.tenant.as_ref(), "purge-split-b");
        assert_eq!(m.matched_tenants, vec![tenant("purge-split-b")]);
        tree.remove_tenant_all(&tenant("purge-split-b"));
        assert_eq!(tree.total_token_size(), 0);
        assert!(tree.root.children.is_empty());
    }

    {
        let tree = Arc::new(TokenTree::new());
        tree.insert_tokens(&make_tokens(97_000, 1), "purge-stall");
        let pass = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_pass = Arc::clone(&pass);
        with_before_purge_pass_hook(
            move || {
                let n = hook_pass.fetch_add(1, Ordering::AcqRel) as u32;
                assert!(n < 64, "remove_tenant_all exceeded pass cap");
                hook_tree.insert_tokens(&make_tokens(97_100 + n * 64, 1), "purge-stall");
            },
            || tree.remove_tenant_all(&tenant("purge-stall")),
        );
        assert_eq!(
            pass.load(Ordering::Acquire),
            TokenTree::MAX_NON_SHRINKING_PASSES
        );
        assert_eq!(tree.tenant_token_size(&tenant("purge-stall")), PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "purge-stall"), PAGE_SIZE);
    }

    {
        let tree = Arc::new(TokenTree::new());
        let cap = TokenTree::MAX_EVICTION_PASSES;
        tree.insert_tokens(&make_tokens(98_000, cap + 2), "purge-cap");
        let pass = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_pass = Arc::clone(&pass);
        with_before_purge_pass_hook(
            move || {
                let n = hook_pass.fetch_add(1, Ordering::AcqRel);
                assert!(n < 64, "remove_tenant_all exceeded pass cap");
                hook_tree.insert_tokens(
                    &make_tokens(200_000 + (n as u32) * 2_000, cap + 1 - n),
                    "purge-cap",
                );
            },
            || tree.remove_tenant_all(&tenant("purge-cap")),
        );
        assert_eq!(pass.load(Ordering::Acquire), cap);
        assert_eq!(
            tree.tenant_token_size(&tenant("purge-cap")),
            reachable_tokens(&tree, "purge-cap")
        );
        assert_eq!(tree.tenant_token_size(&tenant("purge-cap")), 2 * PAGE_SIZE);
    }
}

#[test]
fn lfu_restart_dedups_expired_split_ancestor_and_same_lineage_siblings() {
    let p = make_tokens(210_000, 1);
    let q = make_tokens(211_000, 1);
    let r = make_tokens(212_000, 1);
    let s = make_tokens(213_000, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);
    let mut pqr = pq.clone();
    pqr.extend_from_slice(&r);
    let mut pqrs = pqr.clone();
    pqrs.extend_from_slice(&s);

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pqr, "exp-a");
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let pq_hook = pq.clone();
        let p_hook = p.clone();
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.insert_tokens(&pq_hook, "exp-a");
                    hook_tree.insert_tokens(&p_hook, "exp-a");
                    let q_weak = Arc::downgrade(&path_nodes(&hook_tree, &pq_hook)[1]);
                    hook_tree.evict_tenant(&tenant("exp-a"), PAGE_SIZE);
                    assert_eq!(q_weak.strong_count(), 0);
                }
            },
            || tree.insert_tokens(&pqrs, "exp-a"),
        );
        assert!(step.load(Ordering::Acquire) >= 3);
        assert_eq!(hit_counts(&path_nodes(&tree, &pqrs)), vec![4, 1]);
        assert_eq!(tree.tenant_token_size(&tenant("exp-a")), 4 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "exp-a"), 4 * PAGE_SIZE);
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pqr, "sib-a");
        tree.insert_tokens(&p, "sib-a");
        let nodes_before = path_nodes(&tree, &pqr);
        assert_eq!(nodes_before.len(), 2);
        assert_eq!(nodes_before[0].creation_time, nodes_before[1].creation_time);
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let pq_hook = pq.clone();
        with_before_replay_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 1 {
                    hook_tree.insert_tokens(&pq_hook, "sib-c");
                }
            },
            || tree.match_and_insert(&pqrs, "sib-a"),
        );
        assert_eq!(hit_counts(&path_nodes(&tree, &pqrs)), vec![5, 4, 3, 1]);
        assert_eq!(tree.tenant_token_size(&tenant("sib-a")), 4 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "sib-a"), 4 * PAGE_SIZE);
    }

    {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pq, "fp-a");
        tree.insert_tokens(&pqr, "fp-a");
        let r_node = Arc::clone(&path_nodes(&tree, &pqr)[1]);
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        let p_hook = p.clone();
        with_before_replay_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_hook, "fp-c");
                    let taken = hook_tree
                        .remove_tenant_and_cleanup(&r_node, &tenant("fp-a"), 0)
                        .0;
                    assert_eq!(taken, PAGE_SIZE);
                }
            },
            || tree.match_and_insert(&pqr, "fp-a"),
        );
        assert_eq!(hit_counts(&path_nodes(&tree, &pqr)), vec![5, 4, 1]);
        assert_eq!(tree.tenant_token_size(&tenant("fp-a")), 3 * PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "fp-a"), 3 * PAGE_SIZE);
    }

    {
        let depth = 128usize;
        let full = make_tokens(220_000, depth + 1);
        let chain = &full[..depth * PAGE_SIZE];
        let tree = TokenTree::with_policy(EvictionPolicy::Lfu);
        tree.insert_tokens(chain, "deep-a");
        for pages in (1..depth).rev() {
            tree.insert_tokens(&chain[..pages * PAGE_SIZE], "deep-a");
        }
        tree.insert_tokens(chain, "deep-b");
        tree.match_and_insert(&full, "deep-c");
        let nodes = path_nodes(&tree, &full);
        assert_eq!(nodes.len(), depth + 1);
        assert_eq!(nodes[0].hit_count.load(Ordering::Relaxed), depth as u64 + 3);
        assert_eq!(nodes[depth - 1].hit_count.load(Ordering::Relaxed), 4);
        assert_eq!(nodes[depth].hit_count.load(Ordering::Relaxed), 1);
        assert_eq!(tree.tenant_token_size(&tenant("deep-b")), chain.len());
        assert_eq!(tree.tenant_token_size(&tenant("deep-c")), full.len());
    }

    {
        let depth = 256usize;
        let full = make_tokens(225_000, depth + 1);
        let chain = &full[..depth * PAGE_SIZE];
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        for pages in 1..=depth {
            tree.insert_tokens(&chain[..pages * PAGE_SIZE], "deep-r-a");
        }
        let before = hit_counts(&path_nodes(&tree, chain));
        let step = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_step = Arc::clone(&step);
        with_before_insert_step_hook(
            move || {
                if hook_step.fetch_add(1, Ordering::AcqRel) == depth {
                    hook_tree.evict_tenant(&tenant("deep-r-b"), 0);
                }
            },
            || tree.insert_tokens(&full, "deep-r-b"),
        );
        assert!(step.load(Ordering::Acquire) > 2 * depth);
        let after = hit_counts(&path_nodes(&tree, &full));
        assert_eq!(after.len(), depth + 1);
        for i in 0..depth {
            assert_eq!(after[i], before[i] + 1);
        }
        assert_eq!(after[depth], 1);
        assert_eq!(tree.tenant_token_size(&tenant("deep-r-b")), full.len());
        assert_eq!(reachable_tokens(&tree, "deep-r-b"), full.len());
    }
}

#[test]
fn evict_tenant_atomic_budget_and_empty_scan_retry() {
    let p = make_tokens(230_000, 1);
    let q = make_tokens(231_000, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&q);

    {
        let tree = TokenTree::new();
        let id = tenant("ev-bound");
        tree.insert_tokens(&p, "ev-bound");
        tree.insert_tokens(&pq, "ev-bound");
        let nodes = path_nodes(&tree, &pq);
        let (p_node, q_node) = (&nodes[0], &nodes[1]);
        assert_eq!(tree.remove_tenant_and_cleanup(p_node, &id, 0).0, 0);
        assert_eq!(tree.tenant_token_size(&id), 2 * PAGE_SIZE);
        assert_eq!(
            tree.remove_tenant_and_cleanup(q_node, &id, 3 * PAGE_SIZE).0,
            0
        );
        assert_eq!(
            tree.remove_tenant_and_cleanup(q_node, &id, 2 * PAGE_SIZE).0,
            0
        );
        assert_eq!(tree.tenant_token_size(&id), 2 * PAGE_SIZE);
        let (taken, promoted) = tree.remove_tenant_and_cleanup(q_node, &id, PAGE_SIZE);
        assert_eq!(taken, PAGE_SIZE);
        assert!(promoted.is_some());
        assert_eq!(tree.tenant_token_size(&id), PAGE_SIZE);
        assert_eq!(tree.total_token_size(), PAGE_SIZE);
        assert_eq!(tree.remove_tenant_and_cleanup(q_node, &id, 0).0, 0);
        assert_eq!(tree.tenant_token_size(&id), PAGE_SIZE);
        assert_eq!(tree.total_token_size(), PAGE_SIZE);
        assert_eq!(tree.remove_tenant_and_cleanup(p_node, &id, PAGE_SIZE).0, 0);
        assert!(p_node.tenant_last_access_time.contains_key("ev-bound"));
        assert_eq!(
            tree.remove_tenant_and_cleanup(p_node, &tenant("ev-absent"), 0)
                .0,
            0
        );
    }

    for tree_wide in [false, true] {
        let tree = Arc::new(TokenTree::new());
        let name = if tree_wide { "ev-lock-wide" } else { "ev-lock" };
        let key = intern_tenant(name);
        let id = tenant(name);
        tree.insert_tokens(&p, name);
        tree.insert_tokens(&pq, name);
        let nodes = path_nodes(&tree, &pq);
        let (p_node, q_node) = (Arc::clone(&nodes[0]), Arc::clone(&nodes[1]));
        let fired = Arc::new(AtomicUsize::new(0));
        let ht = Arc::clone(&tree);
        let hq = Arc::clone(&q_node);
        let hf = Arc::clone(&fired);
        with_before_evict_remove_hook(
            move || {
                hf.fetch_add(1, Ordering::AcqRel);
                assert!(hq.write_lock().try_lock().is_none());
                assert!(matches!(
                    ht.tenant_token_count.try_get(name),
                    dashmap::try_result::TryResult::Locked
                ));
                assert!(hq.tenant_last_access_time.contains_key(name));
                assert_eq!(ht.total_token_size(), 2 * PAGE_SIZE);
            },
            || {
                if tree_wide {
                    tree.evict_tenant_by_size(PAGE_SIZE);
                } else {
                    tree.evict_tenant(&id, PAGE_SIZE);
                }
            },
        );
        assert_eq!(fired.load(Ordering::Acquire), 1);
        assert_eq!(tree.tenant_token_size(&id), PAGE_SIZE);
        assert_eq!(tree.total_token_size(), PAGE_SIZE);
        assert!(tree.root_tenants.contains(key.slot()));
        assert!(p_node.tenant_last_access_time.contains_key(name));
        assert!(p_node.children.is_empty());
        assert_eq!(
            tree.remove_tenant_tokens(&p_node, name, Budget::Tree(PAGE_SIZE)),
            0
        );
        assert_eq!(tree.tenant_token_size(&id), PAGE_SIZE);
    }

    {
        let tree = Arc::new(TokenTree::new());
        let id = tenant("ev-mixed-pq");
        let key = intern_tenant("ev-mixed-pq");
        tree.insert_tokens(&p, "ev-mixed-pq");
        tree.insert_tokens(&pq, "ev-mixed-pq");
        let nodes = path_nodes(&tree, &pq);
        let (p_node, q_node) = (Arc::clone(&nodes[0]), Arc::clone(&nodes[1]));
        let wide_checked = Arc::new(AtomicUsize::new(0));
        let ht = Arc::clone(&tree);
        let hq = Arc::clone(&q_node);
        let hw = Arc::clone(&wide_checked);
        let calls = Arc::new(AtomicUsize::new(0));
        let hc = Arc::clone(&calls);
        with_after_collect_leaves_hook(
            move || {
                if hc.fetch_add(1, Ordering::AcqRel) == 0 {
                    let wt = Arc::clone(&ht);
                    let wq = Arc::clone(&hq);
                    let wf = Arc::clone(&hw);
                    thread::scope(|s| {
                        s.spawn(move || {
                            let bt = Arc::clone(&wt);
                            with_before_evict_remove_hook(
                                move || {
                                    wf.fetch_add(1, Ordering::AcqRel);
                                    assert!(wq.write_lock().try_lock().is_none());
                                    assert!(matches!(
                                        bt.tenant_token_count.try_get("ev-mixed-pq"),
                                        dashmap::try_result::TryResult::Locked
                                    ));
                                    assert!(wq.tenant_last_access_time.contains_key("ev-mixed-pq"));
                                },
                                || wt.evict_tenant_by_size(PAGE_SIZE),
                            );
                        });
                    });
                }
            },
            || tree.evict_tenant(&id, PAGE_SIZE),
        );
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(wide_checked.load(Ordering::Acquire), 1);
        assert_eq!(tree.tenant_token_size(&id), PAGE_SIZE);
        assert_eq!(reachable_tokens(&tree, "ev-mixed-pq"), PAGE_SIZE);
        assert_eq!(tree.total_token_size(), PAGE_SIZE);
        assert!(tree.root_tenants.contains(key.slot()));
        assert!(p_node.tenant_last_access_time.contains_key("ev-mixed-pq"));
        assert!(p_node.children.is_empty());
    }

    {
        let tree = TokenTree::new();
        let t1 = intern_tenant("ev-wide-small");
        let t2 = intern_tenant("ev-wide-large");
        tree.insert_tokens(&p, "ev-wide-small");
        tree.insert_tokens(&p, "ev-wide-large");
        tree.insert_tokens(&pq, "ev-wide-large");
        assert_eq!(tree.total_token_size(), 3 * PAGE_SIZE);
        tree.evict_tenant_by_size(2 * PAGE_SIZE);
        assert_eq!(tree.tenant_token_size(&tenant("ev-wide-small")), 0);
        assert_eq!(
            tree.tenant_token_size(&tenant("ev-wide-large")),
            2 * PAGE_SIZE
        );
        assert_eq!(tree.total_token_size(), 2 * PAGE_SIZE);
        assert!(!tree.root_tenants.contains(t1.slot()));
        assert!(tree.root_tenants.contains(t2.slot()));
    }

    for mixed in [false, true] {
        for chain in [true, false] {
            for round in 0..64u32 {
                let tree = TokenTree::new();
                let name = if mixed { "ev-conc-mix" } else { "ev-conc" };
                let key = intern_tenant(name);
                let id = tenant(name);
                let a = make_tokens(240_000 + round * 64, 1);
                let b = make_tokens(240_000 + round * 64 + 32, 1);
                if chain {
                    let mut ab = a.clone();
                    ab.extend_from_slice(&b);
                    tree.insert_tokens(&a, name);
                    tree.insert_tokens(&ab, name);
                } else {
                    tree.insert_tokens(&a, name);
                    tree.insert_tokens(&b, name);
                }
                let barrier = std::sync::Barrier::new(2);
                thread::scope(|scope| {
                    scope.spawn(|| {
                        barrier.wait();
                        if mixed {
                            tree.evict_tenant_by_size(PAGE_SIZE);
                        } else {
                            tree.evict_tenant(&id, PAGE_SIZE);
                        }
                    });
                    scope.spawn(|| {
                        barrier.wait();
                        tree.evict_tenant(&id, PAGE_SIZE);
                    });
                });
                assert_eq!(tree.tenant_token_size(&id), PAGE_SIZE);
                assert_eq!(reachable_tokens(&tree, name), PAGE_SIZE);
                assert_eq!(tree.total_token_size(), PAGE_SIZE);
                assert!(tree.root_tenants.contains(key.slot()));
            }
        }
    }

    {
        let tree = Arc::new(TokenTree::new());
        let id = tenant("ev-retry");
        tree.insert_tokens(&p, "ev-keeper");
        tree.insert_tokens(&p, "ev-retry");
        tree.insert_tokens(&pq, "ev-retry");
        let nodes = path_nodes(&tree, &pq);
        let (p_node, q_node) = (Arc::clone(&nodes[0]), Arc::clone(&nodes[1]));
        let before_calls = Arc::new(AtomicUsize::new(0));
        let after_calls = Arc::new(AtomicUsize::new(0));
        let saved_ts = Arc::new(AtomicU64::new(0));
        let p_before = Arc::clone(&p_node);
        let bc = Arc::clone(&before_calls);
        let ts_before = Arc::clone(&saved_ts);
        let t_after = Arc::clone(&tree);
        let p_after = Arc::clone(&p_node);
        let q_after = Arc::clone(&q_node);
        let ac = Arc::clone(&after_calls);
        let ts_after = Arc::clone(&saved_ts);
        with_before_collect_leaves_hook(
            move || {
                if bc.fetch_add(1, Ordering::AcqRel) == 1 {
                    let (_, ts) = p_before
                        .tenant_last_access_time
                        .remove("ev-retry")
                        .expect("prefix held");
                    ts_before.store(ts, Ordering::Release);
                }
            },
            || {
                with_after_collect_leaves_hook(
                    move || {
                        let call = ac.fetch_add(1, Ordering::AcqRel);
                        if call == 0 {
                            let taken = t_after
                                .remove_tenant_and_cleanup(&q_after, &tenant("ev-retry"), 0)
                                .0;
                            assert_eq!(taken, PAGE_SIZE);
                        } else if call == 1 {
                            p_after.tenant_last_access_time.insert(
                                intern_tenant("ev-retry"),
                                ts_after.load(Ordering::Acquire),
                            );
                        }
                    },
                    || tree.evict_tenant(&id, 0),
                );
            },
        );
        assert_eq!(before_calls.load(Ordering::Acquire), 3);
        assert_eq!(after_calls.load(Ordering::Acquire), 3);
        assert_eq!(tree.tenant_token_size(&id), 0);
        assert_eq!(reachable_tokens(&tree, "ev-retry"), 0);
        assert!(p_node.tenant_last_access_time.contains_key("ev-keeper"));
        assert_eq!(tree.tenant_token_size(&tenant("ev-keeper")), PAGE_SIZE);
    }
}

#[test]
fn holds_full_hit_edge_matches_lfu_and_mru_only() {
    for (policy, expected) in [
        (EvictionPolicy::Lru, false),
        (EvictionPolicy::Lfu, true),
        (EvictionPolicy::Mru, true),
        (EvictionPolicy::Fifo, false),
        (EvictionPolicy::Filo, false),
        (EvictionPolicy::Priority, false),
    ] {
        assert_eq!(
            TokenTree::with_policy(policy).holds_full_hit_edge(),
            expected,
            "policy {policy:?}"
        );
    }

    let p = make_tokens(250_001, 1);
    let mut pq = p.clone();
    pq.extend_from_slice(&make_tokens(250_101, 1));
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lru));
        tree.insert_tokens(&pq, "a");
        let snaps = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_snaps = Arc::clone(&snaps);
        let p_hook = p.clone();
        let res = with_after_snapshot_hook(
            move || {
                if hook_snaps.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&p_hook, "b");
                }
            },
            || {
                if fused {
                    tree.match_and_insert_with(&pq, |_| None)
                } else {
                    tree.match_prefix_with_counts(&pq)
                }
            },
        );
        assert_eq!(snaps.load(Ordering::Acquire), 1);
        assert_eq!(res.matched_token_count, 2 * PAGE_SIZE);
    }
}

#[test]
fn evict_tenant_enqueues_leaves_under_stale_internal_candidates() {
    {
        let tree = Arc::new(TokenTree::with_config(1, EvictionPolicy::Lfu));
        let a = tenant("A");
        let hot = [3u32; 8];
        tree.insert_tokens(&[1], "A");
        for _ in 0..3 {
            tree.insert_tokens(&hot, "A");
        }
        assert_eq!(tree.tenant_token_size(&a), 9);

        let collects = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_collects = Arc::clone(&collects);
        with_after_collect_leaves_hook(
            move || {
                if hook_collects.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&[1, 2], "A");
                }
            },
            || tree.evict_tenant(&a, 8),
        );

        assert_eq!(collects.load(Ordering::Acquire), 1);
        assert_eq!(tree.tenant_token_size(&a), 8);
        assert_eq!(reachable_tokens(&tree, "A"), 8);
        assert_eq!(tree.match_prefix_with_counts(&hot).matched_token_count, 8);
        assert_eq!(tree.match_prefix_with_counts(&[1]).matched_token_count, 0);
        assert_eq!(
            tree.match_prefix_with_counts(&[1, 2]).matched_token_count,
            0
        );
    }

    {
        let tree = Arc::new(TokenTree::with_config(1, EvictionPolicy::Lfu));
        let a = tenant("A");
        let hot = [3u32; 8];
        tree.insert_tokens(&[1], "A");
        for _ in 0..4 {
            tree.insert_tokens(&hot, "A");
        }
        let collects = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_collects = Arc::clone(&collects);
        with_after_collect_leaves_hook(
            move || {
                if hook_collects.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&[1, 2, 4], "A");
                    hook_tree.insert_tokens(&[1, 5], "A");
                }
            },
            || tree.evict_tenant(&a, 8),
        );
        assert_eq!(collects.load(Ordering::Acquire), 1);
        assert_eq!(tree.tenant_token_size(&a), 8);
        assert_eq!(reachable_tokens(&tree, "A"), 8);
        assert_eq!(tree.match_prefix_with_counts(&hot).matched_token_count, 8);
        assert_eq!(tree.match_prefix_with_counts(&[1]).matched_token_count, 0);
    }

    {
        let tree = Arc::new(TokenTree::with_config(1, EvictionPolicy::Mru));
        let a = tenant("A");
        let cold = [3u32; 8];
        tree.insert_tokens(&cold, "A");
        tree.insert_tokens(&[1], "A");
        let collects = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_collects = Arc::clone(&collects);
        with_after_collect_leaves_hook(
            move || {
                if hook_collects.fetch_add(1, Ordering::AcqRel) == 0 {
                    hook_tree.insert_tokens(&[1, 2], "A");
                }
            },
            || tree.evict_tenant(&a, 8),
        );
        assert_eq!(collects.load(Ordering::Acquire), 1);
        assert_eq!(tree.tenant_token_size(&a), 8);
        assert_eq!(reachable_tokens(&tree, "A"), 8);
        assert_eq!(tree.match_prefix_with_counts(&cold).matched_token_count, 8);
        assert_eq!(tree.match_prefix_with_counts(&[1]).matched_token_count, 0);
    }

    for (n_stale, expected_collects) in [
        (TokenTree::MAX_EVICTION_PASSES, 1usize),
        (TokenTree::MAX_EVICTION_PASSES + 1, 2usize),
    ] {
        let tree = Arc::new(TokenTree::with_config(1, EvictionPolicy::Lfu));
        let a = tenant("A");
        let hot = [3u32; 40];
        for i in 0..n_stale {
            tree.insert_tokens(&[100 + i as u32], "A");
        }
        for _ in 0..3 {
            tree.insert_tokens(&hot, "A");
        }
        let collects = Arc::new(AtomicUsize::new(0));
        let hook_tree = Arc::clone(&tree);
        let hook_collects = Arc::clone(&collects);
        with_after_collect_leaves_hook(
            move || {
                if hook_collects.fetch_add(1, Ordering::AcqRel) == 0 {
                    for i in 0..n_stale {
                        hook_tree.insert_tokens(&[100 + i as u32, 1], "A");
                    }
                }
            },
            || tree.evict_tenant(&a, 40),
        );
        assert_eq!(collects.load(Ordering::Acquire), expected_collects);
        assert_eq!(tree.tenant_token_size(&a), 40);
        assert_eq!(reachable_tokens(&tree, "A"), 40);
        assert_eq!(tree.match_prefix_with_counts(&hot).matched_token_count, 40);
    }

    {
        let tree = Arc::new(TokenTree::with_config(1, EvictionPolicy::Lfu));
        let a = tenant("A");
        let hot = [3u32; 8];
        tree.insert_tokens(&[1], "A");
        for _ in 0..3 {
            tree.insert_tokens(&hot, "A");
        }
        let stop = AtomicBool::new(false);
        let started = AtomicBool::new(false);
        thread::scope(|scope| {
            let writer = scope.spawn(|| {
                started.store(true, Ordering::Release);
                while !stop.load(Ordering::Acquire) {
                    tree.insert_tokens(&[1, 2], "A");
                }
            });
            while !started.load(Ordering::Acquire) {
                thread::yield_now();
            }
            tree.evict_tenant(&a, 8);
            stop.store(true, Ordering::Release);
            writer.join().unwrap();
        });
        assert_eq!(tree.tenant_token_size(&a), reachable_tokens(&tree, "A"));
        assert_eq!(tree.total_token_size(), reachable_tokens(&tree, "A"));
    }
}
