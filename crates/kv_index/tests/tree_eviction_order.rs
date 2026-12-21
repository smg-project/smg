use std::{
    collections::BTreeSet,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard,
    },
    thread,
};

use kv_index::{hash_token_path, MatchResult, RadixTree, TenantId, TokenTree, Tree};

// Both trees draw LRU epochs from process-wide atomic counters; serializing each
// tree family's tests keeps consecutive epoch steps predictable without sleeps.
static TOKEN_EPOCH_LOCK: Mutex<()> = Mutex::new(());
static STRING_EPOCH_LOCK: Mutex<()> = Mutex::new(());

// `Tree::match_prefix_with_counts` refreshes the leaf epoch when `epoch & 0x7 == 0`.
const STRING_MATCH_SAMPLE_PERIOD: usize = 8;

fn lock_unpoisoned(lock: &'static Mutex<()>) -> MutexGuard<'static, ()> {
    lock.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn token_page(start: u32, page_size: usize) -> Vec<u32> {
    (start..start + page_size as u32).collect()
}

fn live_token_paths(tree: &TokenTree, tenant: &str) -> Vec<Vec<u32>> {
    tree.iter_entries()
        .filter(|(path, tenants)| {
            !path.is_empty() && tenants.iter().any(|(id, _)| id.as_ref() == tenant)
        })
        .map(|(path, _)| path)
        .collect()
}

fn live_string_paths(tree: &Tree, tenant: &str) -> Vec<String> {
    tree.iter_entries()
        .filter(|(path, tenants)| {
            !path.is_empty() && tenants.iter().any(|(id, _)| id.as_ref() == tenant)
        })
        .map(|(path, _)| path)
        .collect()
}

#[test]
fn token_tree_size_eviction_drops_older_disjoint_leaf_first() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("tenant1");
    let older = token_page(100, page);
    let newer = token_page(200, page);

    tree.insert_tokens(&older, "tenant1");
    tree.insert_tokens(&newer, "tenant1");
    assert_eq!(tree.total_token_size(), 2 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 2 * page);

    tree.evict_tenant_by_size(page);

    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(tree.match_prefix_with_counts(&older).matched_token_count, 0);
    let kept = tree.match_prefix_with_counts(&newer);
    assert_eq!(kept.matched_token_count, page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn token_tree_size_eviction_drops_older_branching_leaf_first() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("tenant1");
    let shared = token_page(100, page);
    let mut older = shared.clone();
    older.extend(token_page(200, page));
    let mut newer = shared;
    newer.extend(token_page(300, page));

    tree.insert_tokens(&older, "tenant1");
    tree.insert_tokens(&newer, "tenant1");
    assert_eq!(tree.total_token_size(), 3 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 3 * page);

    tree.evict_tenant_by_size(2 * page);

    assert_eq!(tree.total_token_size(), 2 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 2 * page);
    assert_eq!(
        tree.match_prefix_with_counts(&older).matched_token_count,
        page
    );
    let kept = tree.match_prefix_with_counts(&newer);
    assert_eq!(kept.matched_token_count, 2 * page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn token_tree_match_prefix_with_counts_promotes_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("tenant1");
    let first = token_page(100, page);
    let second = token_page(200, page);

    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");

    let hit = tree.match_prefix_with_counts(&first);
    assert_eq!(hit.matched_token_count, page);
    assert_eq!(hit.tenant.as_ref(), "tenant1");

    tree.evict_tenant_by_size(page);

    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    let kept = tree.match_prefix_with_counts(&first);
    assert_eq!(kept.matched_token_count, page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn token_tree_match_and_insert_with_promotes_older_leaf_on_cold_and_warm_cache() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    // Two consecutive runs step the global counter by 6 (not a multiple of 16),
    // so at least one leaf starts with an unpopulated `last_tenant` cache.
    for _ in 0..2 {
        let tree = TokenTree::new();
        let page = tree.page_size();
        let first = token_page(100, page);
        let second = token_page(200, page);

        tree.insert_tokens(&first, "tenant1");
        tree.insert_tokens(&second, "tenant1");

        let hit = tree.match_and_insert_with(&first, |_| None);
        assert_eq!(hit.matched_token_count, page);
        assert_eq!(hit.tenant.as_ref(), "tenant1");

        tree.evict_tenant_by_size(page);

        assert_eq!(tree.total_token_size(), page);
        assert_eq!(tree.tenant_token_size(&tenant), page);
        assert_eq!(
            tree.match_prefix_with_counts(&second).matched_token_count,
            0
        );
        assert_eq!(
            tree.match_prefix_with_counts(&first).matched_token_count,
            page
        );
    }

    // Warm `last_tenant` cache path: populate `first`'s cache, insert a newer
    // leaf `third`, then promote `first` via `match_and_insert_with`.
    let tree = TokenTree::new();
    let page = tree.page_size();
    let first = token_page(100, page);
    let second = token_page(200, page);
    let third = token_page(300, page);

    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );
    tree.insert_tokens(&third, "tenant1");

    let hit = tree.match_and_insert_with(&first, |_| None);
    assert_eq!(hit.matched_token_count, page);
    assert_eq!(hit.tenant.as_ref(), "tenant1");

    tree.evict_tenant_by_size(page);

    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    assert_eq!(tree.match_prefix_with_counts(&third).matched_token_count, 0);
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );

    // Partial match inside a multi-page leaf also refreshes its LRU stamp.
    let tree = TokenTree::new();
    let mut first_long = token_page(400, page);
    first_long.extend(token_page(450, page));
    let mut second_long = token_page(500, page);
    second_long.extend(token_page(550, page));

    tree.insert_tokens(&first_long, "tenant1");
    tree.insert_tokens(&second_long, "tenant1");

    let partial = tree.match_and_insert_with(&first_long[..page], |_| None);
    assert_eq!(partial.matched_token_count, page);
    assert_eq!(partial.tenant.as_ref(), "tenant1");

    tree.evict_tenant_by_size(2 * page);

    assert_eq!(tree.total_token_size(), 2 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 2 * page);
    assert_eq!(
        tree.match_prefix_with_counts(&second_long)
            .matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&first_long)
            .matched_token_count,
        2 * page
    );
}

#[test]
fn token_tree_match_and_insert_promotes_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    for _ in 0..2 {
        let tree = TokenTree::new();
        let page = tree.page_size();
        let first = token_page(100, page);
        let second = token_page(200, page);

        tree.insert_tokens(&first, "tenant1");
        tree.insert_tokens(&second, "tenant1");

        let hit = tree.match_and_insert(&first, "tenant1");
        assert_eq!(hit.matched_token_count, page);
        assert_eq!(hit.tenant.as_ref(), "tenant1");

        tree.evict_tenant_by_size(page);

        assert_eq!(tree.total_token_size(), page);
        assert_eq!(tree.tenant_token_size(&tenant), page);
        assert_eq!(
            tree.match_prefix_with_counts(&second).matched_token_count,
            0
        );
        assert_eq!(
            tree.match_prefix_with_counts(&first).matched_token_count,
            page
        );
    }
}

#[test]
fn token_tree_radix_trait_and_legacy_match_promote_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    let tree = TokenTree::new();
    let page = tree.page_size();
    let first = token_page(100, page);
    let second = token_page(200, page);
    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    assert_eq!(
        RadixTree::prefix_match(&tree, &first).as_deref(),
        Some("tenant1")
    );
    tree.evict_tenant_by_size(page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );

    let tree = TokenTree::new();
    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    let (matched, matched_tenant) = tree.prefix_match_legacy(&first);
    assert_eq!(matched, first);
    assert_eq!(matched_tenant, "tenant1");
    tree.evict_tenant_by_size(page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );
}

#[test]
fn token_tree_per_tenant_eviction_respects_insert_and_read_order() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    let tree = TokenTree::new();
    let page = tree.page_size();
    let first = token_page(100, page);
    let second = token_page(200, page);
    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    tree.evict_tenant(&tenant, page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(tree.match_prefix_with_counts(&first).matched_token_count, 0);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        page
    );

    let tree = TokenTree::new();
    tree.insert_tokens(&first, "tenant1");
    tree.insert_tokens(&second, "tenant1");
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );
    tree.evict_tenant(&tenant, page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&second).matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&first).matched_token_count,
        page
    );
}

#[test]
fn token_tree_three_leaf_partial_eviction_evicts_untouched_leaves_in_lru_order() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("tenant1");
    let leaf_a = token_page(100, page);
    let leaf_b = token_page(200, page);
    let leaf_c = token_page(300, page);

    tree.insert_tokens(&leaf_a, "tenant1");
    tree.insert_tokens(&leaf_b, "tenant1");
    tree.insert_tokens(&leaf_c, "tenant1");
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_a).matched_token_count,
        page
    );

    // First eviction removes `leaf_b`; inspect survivors read-only so the
    // relative LRU order between `leaf_c` and `leaf_a` stays untouched.
    tree.evict_tenant_by_size(2 * page);
    assert_eq!(tree.total_token_size(), 2 * page);
    assert_eq!(tree.tenant_token_size(&tenant), 2 * page);
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        0
    );
    let remaining = live_token_paths(&tree, "tenant1");
    assert_eq!(remaining.len(), 2);
    assert!(remaining.contains(&leaf_a));
    assert!(remaining.contains(&leaf_c));
    assert!(!remaining.contains(&leaf_b));

    tree.evict_tenant_by_size(page);
    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_c).matched_token_count,
        0
    );
    let kept = tree.match_prefix_with_counts(&leaf_a);
    assert_eq!(kept.matched_token_count, page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");

    // Reinserting `leaf_b` gives an unread leaf a newer stamp than read `leaf_a`,
    // distinguishing LRU recency from LFU or sticky read preference.
    tree.insert_tokens(&leaf_b, "tenant1");
    tree.evict_tenant_by_size(page);
    assert_eq!(tree.total_token_size(), page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_a).matched_token_count,
        0
    );
    let kept = tree.match_prefix_with_counts(&leaf_b);
    assert_eq!(kept.matched_token_count, page);
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn string_tree_size_eviction_drops_older_disjoint_leaf_first() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");
    assert_eq!(tree.total_char_size(), 2 * one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), 2 * one_leaf);

    tree.evict_tenant_by_size(one_leaf);

    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(tree.prefix_match_tenant("alpha_leaf", "tenant1"), "");
    let kept = tree.match_prefix_with_counts("bravo_leaf");
    assert_eq!(kept.matched_char_count, "bravo_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
    assert_eq!(
        tree.prefix_match_tenant("bravo_leaf", "tenant1"),
        "bravo_leaf"
    );
}

#[test]
fn string_tree_size_eviction_drops_older_branching_leaf_first() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("shared/alpha", "tenant1");
    let first_total = tree.total_char_size();
    let node_weight = first_total - "shared/alpha".chars().count();

    tree.insert_text("shared/bravo", "tenant1");
    let both_total = tree.total_char_size();
    let leaf_size = "alpha".chars().count() + node_weight;
    let expected_after = both_total - leaf_size;

    tree.evict_tenant_by_size(expected_after);

    assert_eq!(tree.total_char_size(), expected_after);
    assert_eq!(tree.tenant_char_size(&tenant), expected_after);
    assert_eq!(
        tree.match_prefix_with_counts("shared/alpha")
            .matched_char_count,
        "shared/".chars().count()
    );
    assert_eq!(
        tree.prefix_match_tenant("shared/alpha", "tenant1"),
        "shared/"
    );
    let kept = tree.match_prefix_with_counts("shared/bravo");
    assert_eq!(kept.matched_char_count, "shared/bravo".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
    assert_eq!(
        tree.prefix_match_tenant("shared/bravo", "tenant1"),
        "shared/bravo"
    );
}

#[test]
fn string_tree_prefix_match_tenant_promotes_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");

    assert_eq!(
        tree.prefix_match_tenant("alpha_leaf", "tenant1"),
        "alpha_leaf"
    );

    tree.evict_tenant_by_size(one_leaf);

    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(tree.prefix_match_tenant("bravo_leaf", "tenant1"), "");
    let kept = tree.match_prefix_with_counts("alpha_leaf");
    assert_eq!(kept.matched_char_count, "alpha_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn string_tree_match_prefix_with_counts_promotes_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");

    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        let hit = tree.match_prefix_with_counts("alpha_leaf");
        assert_eq!(hit.matched_char_count, "alpha_leaf".chars().count());
        assert_eq!(hit.tenant.as_ref(), "tenant1");
    }

    tree.evict_tenant_by_size(one_leaf);

    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    let kept = tree.match_prefix_with_counts("alpha_leaf");
    assert_eq!(kept.matched_char_count, "alpha_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

#[test]
fn string_tree_radix_trait_and_legacy_match_promote_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    let tree = Tree::new();
    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");
    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        assert_eq!(
            RadixTree::prefix_match(&tree, "alpha_leaf").as_deref(),
            Some("tenant1")
        );
    }
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        "alpha_leaf".chars().count()
    );

    let tree = Tree::new();
    tree.insert_text("alpha_leaf", "tenant1");
    tree.insert_text("bravo_leaf", "tenant1");
    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        let (matched, matched_tenant) = tree.prefix_match_legacy("alpha_leaf");
        assert_eq!(matched, "alpha_leaf");
        assert_eq!(matched_tenant, "tenant1");
    }
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        "alpha_leaf".chars().count()
    );
}

#[test]
fn string_tree_match_and_insert_apis_promote_older_leaf_past_eviction() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("tenant1");

    // match_and_insert_with returning None delegates stamping to `finish_match`.
    let tree = Tree::new();
    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");
    for _ in 0..STRING_MATCH_SAMPLE_PERIOD {
        let hit = tree.match_and_insert_with("alpha_leaf", |_| None);
        assert_eq!(hit.matched_char_count, "alpha_leaf".chars().count());
        assert_eq!(hit.tenant.as_ref(), "tenant1");
    }
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        "alpha_leaf".chars().count()
    );

    // match_and_insert unconditionally stamps the leaf on an exact hit.
    for _ in 0..2 {
        let tree = Tree::new();
        tree.insert_text("alpha_leaf", "tenant1");
        tree.insert_text("bravo_leaf", "tenant1");
        let hit = tree.match_and_insert("alpha_leaf", "tenant1");
        assert_eq!(hit.matched_char_count, "alpha_leaf".chars().count());
        assert_eq!(hit.tenant.as_ref(), "tenant1");

        tree.evict_tenant_by_size(one_leaf);
        assert_eq!(tree.total_char_size(), one_leaf);
        assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
        assert_eq!(
            tree.match_prefix_with_counts("bravo_leaf")
                .matched_char_count,
            0
        );
        assert_eq!(
            tree.match_prefix_with_counts("alpha_leaf")
                .matched_char_count,
            "alpha_leaf".chars().count()
        );
    }
}

#[test]
fn string_tree_three_leaf_partial_eviction_evicts_untouched_leaves_in_lru_order() {
    let _guard = lock_unpoisoned(&STRING_EPOCH_LOCK);
    let tree = Tree::new();
    let tenant: TenantId = Arc::from("tenant1");

    tree.insert_text("alpha_leaf", "tenant1");
    let one_leaf = tree.total_char_size();
    tree.insert_text("bravo_leaf", "tenant1");
    tree.insert_text("charlie_lf", "tenant1");
    assert_eq!(tree.total_char_size(), 3 * one_leaf);

    assert_eq!(
        tree.prefix_match_tenant("alpha_leaf", "tenant1"),
        "alpha_leaf"
    );

    // First eviction removes `bravo_leaf`; inspect survivors read-only so the
    // relative LRU order between `charlie_lf` and `alpha_leaf` stays untouched.
    tree.evict_tenant_by_size(2 * one_leaf);
    assert_eq!(tree.total_char_size(), 2 * one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), 2 * one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        live_string_paths(&tree, "tenant1"),
        vec!["alpha_leaf".to_string(), "charlie_lf".to_string()]
    );

    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("bravo_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(
        tree.match_prefix_with_counts("charlie_lf")
            .matched_char_count,
        0
    );
    let kept = tree.match_prefix_with_counts("alpha_leaf");
    assert_eq!(kept.matched_char_count, "alpha_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");

    // Reinserting `bravo_leaf` gives an unread leaf a newer epoch than read
    // `alpha_leaf`, distinguishing LRU recency from sticky read preference.
    tree.insert_text("bravo_leaf", "tenant1");
    tree.evict_tenant_by_size(one_leaf);
    assert_eq!(tree.total_char_size(), one_leaf);
    assert_eq!(tree.tenant_char_size(&tenant), one_leaf);
    assert_eq!(
        tree.match_prefix_with_counts("alpha_leaf")
            .matched_char_count,
        0
    );
    assert_eq!(tree.prefix_match_tenant("alpha_leaf", "tenant1"), "");
    let kept = tree.match_prefix_with_counts("bravo_leaf");
    assert_eq!(kept.matched_char_count, "bravo_leaf".chars().count());
    assert_eq!(kept.tenant.as_ref(), "tenant1");
}

struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct Rendezvous {
    threads: usize,
    ready: AtomicUsize,
    aborted: AtomicBool,
}

impl Rendezvous {
    fn new(threads: usize) -> Self {
        Self {
            threads,
            ready: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
        }
    }

    fn abort_guard(&self) -> AbortOnPanic<'_> {
        AbortOnPanic(&self.aborted)
    }

    fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    fn wait(&self, round: usize) -> bool {
        let target = (round + 1) * self.threads;
        self.ready.fetch_add(1, Ordering::AcqRel);
        let mut spins = 0_u8;
        while self.ready.load(Ordering::Acquire) < target {
            if self.is_aborted() {
                return false;
            }
            if cfg!(miri) || spins >= 64 {
                thread::yield_now();
            } else {
                spins += 1;
                std::hint::spin_loop();
            }
        }
        !self.is_aborted()
    }
}

fn join_all<'scope>(handles: Vec<thread::ScopedJoinHandle<'scope, ()>>) {
    let mut first_panic = None;
    for handle in handles {
        if let Err(payload) = handle.join() {
            first_panic.get_or_insert(payload);
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
}

fn page_tokens(id: u32, page_size: usize) -> Vec<u32> {
    let base = id.wrapping_mul(page_size as u32);
    (0..page_size as u32)
        .map(|offset| base.wrapping_add(offset))
        .collect()
}

fn concat_pages(first: &[u32], second: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(first.len() + second.len());
    out.extend_from_slice(first);
    out.extend_from_slice(second);
    out
}

fn seed_branching_tree() -> (TokenTree, usize, Vec<u32>, Vec<u32>, Vec<u32>) {
    let tree = TokenTree::new();
    let page = tree.page_size();
    let shared = page_tokens(20, page);
    let leaf_a = concat_pages(&shared, &page_tokens(21, page));
    let leaf_b = concat_pages(&shared, &page_tokens(22, page));

    tree.insert_tokens(&leaf_a, "worker-a");
    tree.insert_tokens(&leaf_b, "worker-a");
    // Refresh `leaf_b` top-down so timestamps satisfy `leaf_a < shared < leaf_b`.
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        2 * page
    );

    (tree, page, shared, leaf_a, leaf_b)
}

#[test]
fn aligned_len_rounds_down_to_whole_pages() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    assert_eq!(tree.aligned_len(0), 0);
    assert_eq!(tree.aligned_len(1), 0);
    assert_eq!(tree.aligned_len(page - 1), 0);
    assert_eq!(tree.aligned_len(page), page);
    assert_eq!(tree.aligned_len(page + 1), page);
    assert_eq!(tree.aligned_len(2 * page + 3), 2 * page);

    let small = TokenTree::with_config(4, tree.eviction_policy());
    assert_eq!(small.aligned_len(0), 0);
    assert_eq!(small.aligned_len(1), 0);
    assert_eq!(small.aligned_len(3), 0);
    assert_eq!(small.aligned_len(4), 4);
    assert_eq!(small.aligned_len(5), 4);
    assert_eq!(small.aligned_len(11), 8);
}

#[test]
fn radix_tree_trait_reports_misses_matched_tenant_and_exact_sizes() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("worker-a");
    let prompt = concat_pages(&page_tokens(1, page), &page_tokens(2, page));
    let disjoint = page_tokens(3, page);

    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 0);
    assert_eq!(RadixTree::prefix_match(&tree, &prompt), None);
    assert_eq!(RadixTree::prefix_match(&tree, &[]), None);

    RadixTree::insert(&tree, &prompt, "worker-a");
    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 2 * page);
    assert_eq!(RadixTree::prefix_match(&tree, &disjoint), None);
    assert_eq!(RadixTree::prefix_match(&tree, &prompt[..page - 1]), None);
    assert_eq!(
        RadixTree::prefix_match(&tree, &prompt).as_deref(),
        Some("worker-a")
    );

    let matched = RadixTree::prefix_match_with_counts(&tree, &prompt);
    assert_eq!(MatchResult::tenant(&matched).as_ref(), "worker-a");
    assert_eq!(MatchResult::matched_count(&matched), 2 * page);
    assert_eq!(MatchResult::input_count(&matched), 2 * page);

    RadixTree::evict(&tree, &tenant, 0);
    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 0);
    assert_eq!(RadixTree::prefix_match(&tree, &prompt), None);

    RadixTree::insert(&tree, &prompt, "worker-a");
    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 2 * page);
    RadixTree::reset(&tree);
    assert_eq!(RadixTree::tenant_size(&tree, &tenant), 0);
}

#[test]
fn evict_tenant_keeps_older_parent_until_newer_child_leaf_evicts() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tenant: TenantId = Arc::from("worker-a");
    let prefix = page_tokens(10, page);
    let full = concat_pages(&prefix, &page_tokens(11, page));

    tree.insert_tokens(&prefix, "worker-a");
    tree.insert_tokens(&full, "worker-a");
    // Top-down matching stamps `prefix` before `full`, so the parent is strictly older.
    assert_eq!(
        tree.match_prefix_with_counts(&full).matched_token_count,
        2 * page
    );

    tree.evict_tenant(&tenant, page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&prefix).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&full).matched_token_count,
        page
    );
}

#[test]
fn branching_eviction_keeps_shared_parent_while_sibling_leaf_lives() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    let tenant: TenantId = Arc::from("worker-a");

    let (tree, page, shared, leaf_a, leaf_b) = seed_branching_tree();
    tree.evict_tenant(&tenant, page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&shared).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_a).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        page
    );

    let (tree, page, shared, leaf_a, leaf_b) = seed_branching_tree();
    tree.evict_tenant_by_size(page);
    assert_eq!(tree.tenant_token_size(&tenant), page);
    assert_eq!(
        tree.match_prefix_with_counts(&shared).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_a).matched_token_count,
        page
    );
    assert_eq!(
        tree.match_prefix_with_counts(&leaf_b).matched_token_count,
        page
    );
}

#[test]
fn concurrent_same_hash_inserts_retain_every_hashed_entry() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    const ROUNDS: usize = if cfg!(miri) { 8 } else { 512 };

    let tree = TokenTree::new();
    let page = tree.page_size();
    let prompts: Vec<(Vec<u32>, u64)> = (0..ROUNDS)
        .map(|round| {
            let tokens = page_tokens(100 + round as u32, page);
            let hash = hash_token_path(&tokens);
            (tokens, hash)
        })
        .collect();
    for (tokens, _) in &prompts {
        tree.insert_tokens(tokens, "worker-a");
    }

    let gate = Rendezvous::new(2);
    thread::scope(|scope| {
        let _scope_abort = gate.abort_guard();
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let tree = &tree;
                let prompts = &prompts;
                let gate = &gate;
                scope.spawn(move || {
                    let _abort = gate.abort_guard();
                    for (round, (tokens, hash)) in prompts.iter().enumerate() {
                        if !gate.wait(round) {
                            break;
                        }
                        tree.insert_tokens_with_hash(tokens, "worker-a", *hash);
                    }
                })
            })
            .collect();
        join_all(handles);
    });

    assert_eq!(tree.hashed_paths(), prompts.len());
    let expected: BTreeSet<Vec<u32>> = prompts.iter().map(|(tokens, _)| tokens.clone()).collect();
    for (tokens, hash) in &prompts {
        let entry = tree.entry_by_hash(*hash);
        assert!(
            entry.as_ref().is_some_and(|(path, tenants)| path == tokens
                && tenants.iter().any(|(t, _)| t.as_ref() == "worker-a")),
            "missing live hashed entry for hash {hash}"
        );
    }
    let listed: BTreeSet<Vec<u32>> = tree
        .iter_entries()
        .filter_map(|(path, _)| (!path.is_empty()).then_some(path))
        .collect();
    assert_eq!(listed, expected);
}

#[test]
fn concurrent_repeating_page_splits_keep_entry_by_hash_reachable() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    const ROUNDS: usize = if cfg!(miri) { 8 } else { 512 };

    let tree = TokenTree::new();
    let page = tree.page_size();
    let items: Vec<(Vec<u32>, Vec<u32>, u64)> = (0..ROUNDS)
        .map(|round| {
            let prefix = page_tokens(10_000 + round as u32, page);
            let prompt = concat_pages(&prefix, &prefix);
            let hash = hash_token_path(&prompt);
            (prefix, prompt, hash)
        })
        .collect();
    for (_, prompt, hash) in &items {
        tree.insert_tokens_with_hash(prompt, "worker-a", *hash);
    }

    let gate = Rendezvous::new(2);
    let split_completed = AtomicUsize::new(0);
    thread::scope(|scope| {
        let _scope_abort = gate.abort_guard();
        let splitter = {
            let tree = &tree;
            let items = &items;
            let gate = &gate;
            let split_completed = &split_completed;
            scope.spawn(move || {
                let _abort = gate.abort_guard();
                for (round, (prefix, _, _)) in items.iter().enumerate() {
                    if !gate.wait(round) {
                        break;
                    }
                    tree.insert_tokens(prefix, "worker-b");
                    split_completed.store(round + 1, Ordering::Release);
                }
            })
        };
        let reader = {
            let tree = &tree;
            let items = &items;
            let gate = &gate;
            let split_completed = &split_completed;
            scope.spawn(move || {
                let _abort = gate.abort_guard();
                for (round, (_, prompt, hash)) in items.iter().enumerate() {
                    if !gate.wait(round) {
                        break;
                    }
                    loop {
                        let entry = tree.entry_by_hash(*hash);
                        assert!(
                            entry.as_ref().is_some_and(|(path, _)| path == prompt),
                            "round {round}: repeating-page split hid live entry for hash {hash}"
                        );
                        if split_completed.load(Ordering::Acquire) > round || gate.is_aborted() {
                            break;
                        }
                    }
                }
            })
        };
        join_all(vec![splitter, reader]);
    });

    for (_, prompt, hash) in &items {
        let entry = tree.entry_by_hash(*hash);
        assert!(
            entry.as_ref().is_some_and(|(path, _)| path == prompt),
            "post-split lookup missed live entry for hash {hash}"
        );
    }
}

#[test]
fn remove_tenant_all_returns_within_bounded_passes_beside_active_writers() {
    let _guard = lock_unpoisoned(&TOKEN_EPOCH_LOCK);
    const WRITERS: usize = 2;
    const POOL_PER_WRITER: usize = if cfg!(miri) { 4 } else { 512 };
    const WRITER_BUDGET: usize = if cfg!(miri) { 128 } else { 150_000 };
    const TOTAL_BUDGET: usize = WRITERS * WRITER_BUDGET;

    let tree = TokenTree::new();
    let page = tree.page_size();
    let target: TenantId = Arc::from("target");
    let bystander: TenantId = Arc::from("bystander");

    let pools: Vec<Vec<Vec<u32>>> = (0..WRITERS)
        .map(|writer| {
            let base_id = 100_000 + (writer * POOL_PER_WRITER) as u32;
            (0..POOL_PER_WRITER)
                .map(|idx| page_tokens(base_id + idx as u32, page))
                .collect()
        })
        .collect();
    for pool in &pools {
        for prompt in pool {
            tree.insert_tokens(prompt, "target");
        }
    }
    tree.insert_tokens(&page_tokens(999_999, page), "bystander");

    let gate = Rendezvous::new(WRITERS + 1);
    let purge_done = AtomicBool::new(false);
    let writes = AtomicUsize::new(0);

    let writes_at_return = thread::scope(|scope| {
        let _scope_abort = gate.abort_guard();
        let _done_guard = SetOnDrop(&purge_done);
        let handles: Vec<_> = pools
            .iter()
            .map(|pool| {
                let tree = &tree;
                let gate = &gate;
                let purge_done = &purge_done;
                let writes = &writes;
                scope.spawn(move || {
                    let _abort = gate.abort_guard();
                    if !gate.wait(0) {
                        return;
                    }
                    for step in 0..WRITER_BUDGET {
                        if purge_done.load(Ordering::Acquire) || gate.is_aborted() {
                            break;
                        }
                        tree.insert_tokens(&pool[step % pool.len()], "target");
                        writes.fetch_add(1, Ordering::Relaxed);
                    }
                })
            })
            .collect();

        if gate.wait(0) {
            tree.remove_tenant_all(&target);
        }
        purge_done.store(true, Ordering::Release);
        let count = writes.load(Ordering::Acquire);
        join_all(handles);
        count
    });

    assert!(
        writes_at_return < TOTAL_BUDGET / 2,
        "remove_tenant_all did not stop within bounded passes (writes={writes_at_return}, budget={TOTAL_BUDGET})"
    );
    assert_eq!(tree.tenant_token_size(&bystander), page);
}
