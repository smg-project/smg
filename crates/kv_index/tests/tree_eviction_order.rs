use std::sync::{Arc, Mutex, MutexGuard};

use kv_index::{RadixTree, TenantId, TokenTree, Tree};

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
