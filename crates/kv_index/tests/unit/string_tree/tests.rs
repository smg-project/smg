use std::{
    sync::{atomic::AtomicBool, mpsc, Barrier},
    thread,
    time::{Duration, Instant},
};

use rand::{
    distr::{Alphanumeric, SampleString},
    rng as thread_rng, RngExt,
};
use tracing_test::traced_test;

use super::*;

fn get_maintained_counts(tree: &Tree) -> HashMap<String, usize> {
    tree.tenant_char_count
        .iter()
        .map(|entry| (entry.key().to_string(), *entry.value()))
        .collect()
}

#[test]
fn test_matched_tenants_all_holders_of_deepest_node() {
    let tree = Tree::new();
    tree.insert_text("hello world", "tenant1");
    tree.insert_text("hello world", "tenant2");
    tree.insert_text("hello", "tenant3");

    let result = tree.match_prefix_with_counts("hello world");
    assert_eq!(result.matched_char_count, 11);
    let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
    tenants.sort_unstable();
    assert_eq!(tenants, ["tenant1", "tenant2"]);
}

#[test]
fn test_matched_tenants_empty_on_no_match() {
    let tree = Tree::new();
    tree.insert_text("hello", "tenant1");

    let result = tree.match_prefix_with_counts("zzz");
    assert_eq!(result.matched_char_count, 0);
    assert!(result.matched_tenants.is_empty());
}

#[test]
fn test_matched_tenants_capped() {
    let tree = Tree::new();
    for i in 0..(MATCHED_TENANTS_CAP + 4) {
        tree.insert_text("hello world", &format!("tenant{i}"));
    }

    let result = tree.match_prefix_with_counts("hello world");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.matched_tenants.len(), MATCHED_TENANTS_CAP);
}

#[test]
fn test_match_and_insert_with_populates_matched_tenants() {
    let tree = Tree::new();
    tree.insert_text("hello world", "tenant1");
    tree.insert_text("hello world", "tenant2");

    let result = tree.match_and_insert_with("hello world", |result| {
        let mut tenants: Vec<&str> = result.matched_tenants.iter().map(AsRef::as_ref).collect();
        tenants.sort_unstable();
        assert_eq!(tenants, ["tenant1", "tenant2"]);
        Some("tenant3")
    });
    assert_eq!(result.matched_char_count, 11);

    let result = tree.match_prefix_with_counts("hello world");
    assert!(result
        .matched_tenants
        .iter()
        .any(|tenant| tenant.as_ref() == "tenant3"));
}

#[test]
fn test_tenant_char_count() {
    let tree = Tree::new();

    tree.insert_text("apple", "tenant1");
    tree.insert_text("apricot", "tenant1");
    tree.insert_text("banana", "tenant1");
    tree.insert_text("amplify", "tenant2");
    tree.insert_text("application", "tenant2");

    let computed_sizes = tree.get_used_size_per_tenant();
    let maintained_counts = get_maintained_counts(&tree);

    println!("Phase 1 - Maintained vs Computed counts:");
    println!("Maintained: {maintained_counts:?}\nComputed: {computed_sizes:?}");
    assert_eq!(
        maintained_counts, computed_sizes,
        "Phase 1: Initial insertions"
    );

    tree.insert_text("apartment", "tenant1");
    tree.insert_text("appetite", "tenant2");
    tree.insert_text("ball", "tenant1");
    tree.insert_text("box", "tenant2");

    let computed_sizes = tree.get_used_size_per_tenant();
    let maintained_counts = get_maintained_counts(&tree);

    println!("Phase 2 - Maintained vs Computed counts:");
    println!("Maintained: {maintained_counts:?}\nComputed: {computed_sizes:?}");
    assert_eq!(
        maintained_counts, computed_sizes,
        "Phase 2: Additional insertions"
    );

    tree.insert_text("zebra", "tenant1");
    tree.insert_text("zebra", "tenant2");
    tree.insert_text("zero", "tenant1");
    tree.insert_text("zero", "tenant2");

    let computed_sizes = tree.get_used_size_per_tenant();
    let maintained_counts = get_maintained_counts(&tree);

    println!("Phase 3 - Maintained vs Computed counts:");
    println!("Maintained: {maintained_counts:?}\nComputed: {computed_sizes:?}");
    assert_eq!(
        maintained_counts, computed_sizes,
        "Phase 3: Overlapping insertions"
    );

    tree.evict_tenant_by_size(10);

    let computed_sizes = tree.get_used_size_per_tenant();
    let maintained_counts = get_maintained_counts(&tree);

    println!("Phase 4 - Maintained vs Computed counts:");
    println!("Maintained: {maintained_counts:?}\nComputed: {computed_sizes:?}");
    assert_eq!(maintained_counts, computed_sizes, "Phase 4: After eviction");
}

fn random_string(len: usize) -> String {
    Alphanumeric.sample_string(&mut thread_rng(), len)
}

#[test]
fn test_cold_start() {
    let tree = Tree::new();

    let (matched_text, tenant) = tree.prefix_match_legacy("hello");

    assert_eq!(matched_text, "");
    assert_eq!(tenant, "empty");
}

#[test]
fn test_exact_match_seq() {
    let tree = Tree::new();
    tree.insert_text("hello", "tenant1");
    tree.pretty_print();
    tree.insert_text("apple", "tenant2");
    tree.pretty_print();
    tree.insert_text("banana", "tenant3");
    tree.pretty_print();

    let (matched_text, tenant) = tree.prefix_match_legacy("hello");
    assert_eq!(matched_text, "hello");
    assert_eq!(tenant, "tenant1");

    let (matched_text, tenant) = tree.prefix_match_legacy("apple");
    assert_eq!(matched_text, "apple");
    assert_eq!(tenant, "tenant2");

    let (matched_text, tenant) = tree.prefix_match_legacy("banana");
    assert_eq!(matched_text, "banana");
    assert_eq!(tenant, "tenant3");
}

#[test]
fn test_exact_match_concurrent() {
    let tree = Arc::new(Tree::new());

    let tree_clone = Arc::clone(&tree);

    let texts = ["hello", "apple", "banana"];
    let tenants = ["tenant1", "tenant2", "tenant3"];

    let mut handles = vec![];

    for i in 0..3 {
        let tree_clone = Arc::clone(&tree_clone);
        let text = texts[i];
        let tenant = tenants[i];

        let handle = thread::spawn(move || {
            tree_clone.insert_text(text, tenant);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let mut handles = vec![];

    let tree_clone = Arc::clone(&tree);

    for i in 0..3 {
        let tree_clone = Arc::clone(&tree_clone);
        let text = texts[i];
        let tenant = tenants[i];

        let handle = thread::spawn(move || {
            let (matched_text, matched_tenant) = tree_clone.prefix_match_legacy(text);
            assert_eq!(matched_text, text);
            assert_eq!(matched_tenant, tenant);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_partial_match_concurrent() {
    let tree = Arc::new(Tree::new());

    let tree_clone = Arc::clone(&tree);

    static TEXTS: [&str; 3] = ["apple", "apabc", "acbdeds"];

    let mut handles = vec![];

    for text in &TEXTS {
        let tree_clone = Arc::clone(&tree_clone);
        let tenant = "tenant0";

        let handle = thread::spawn(move || {
            tree_clone.insert_text(text, tenant);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    let mut handles = vec![];

    let tree_clone = Arc::clone(&tree);

    for text in &TEXTS {
        let tree_clone = Arc::clone(&tree_clone);
        let tenant = "tenant0";

        let handle = thread::spawn(move || {
            let (matched_text, matched_tenant) = tree_clone.prefix_match_legacy(text);
            assert_eq!(matched_text, *text);
            assert_eq!(matched_tenant, tenant);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

static LYRIC_PREFIXES: [&str; 4] = [
    "Clock strikes midnight, I'm still wide awake",
    "Got dreams bigger than these city lights",
    "Time waits for no one, gotta make my move",
    "Started from the bottom, that's no metaphor",
];
static LYRIC_SUFFIXES: [&str; 2] = [
    "Got too much to prove, ain't got time to lose",
    "History in the making, yeah, you can't erase this",
];

fn spawn_lyric_inserts(tree: &Arc<Tree>) -> Vec<thread::JoinHandle<()>> {
    let mut handles = vec![];
    for (i, prefix) in LYRIC_PREFIXES.iter().enumerate() {
        for suffix in &LYRIC_SUFFIXES {
            let tree_clone = Arc::clone(tree);
            let text = format!("{prefix} {suffix}");
            let tenant = format!("tenant{i}");
            handles.push(thread::spawn(move || {
                tree_clone.insert_text(&text, &tenant);
            }));
        }
    }
    handles
}

#[test]
fn test_group_prefix_insert_match_concurrent() {
    let tree = Arc::new(Tree::new());

    for handle in spawn_lyric_inserts(&tree) {
        handle.join().unwrap();
    }

    tree.pretty_print();

    let mut handles = vec![];

    for (i, prefix) in LYRIC_PREFIXES.iter().enumerate() {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            let (matched_text, matched_tenant) = tree_clone.prefix_match_legacy(prefix);
            let tenant = format!("tenant{i}");
            assert_eq!(matched_text, *prefix);
            assert_eq!(matched_tenant, tenant);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_mixed_concurrent_insert_match() {
    let tree = Arc::new(Tree::new());
    let mut handles = spawn_lyric_inserts(&tree);

    for prefix in &LYRIC_PREFIXES {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            let (_matched_text, _matched_tenant) = tree_clone.prefix_match_legacy(prefix);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_utf8_split_seq() {
    let tree = Arc::new(Tree::new());

    static TEST_PAIRS: [(&str, &str); 3] = [
        ("你好嗎", "tenant1"),
        ("你好喔", "tenant2"),
        ("你心情好嗎", "tenant3"),
    ];

    for (text, tenant) in &TEST_PAIRS {
        tree.insert_text(text, tenant);
    }

    tree.pretty_print();

    for (text, tenant) in &TEST_PAIRS {
        let (matched_text, matched_tenant) = tree.prefix_match_legacy(text);
        assert_eq!(matched_text, *text);
        assert_eq!(matched_tenant, *tenant);
    }
}

#[test]
fn test_utf8_split_concurrent() {
    let tree = Arc::new(Tree::new());

    static TEST_PAIRS: [(&str, &str); 3] = [
        ("你好嗎", "tenant1"),
        ("你好喔", "tenant2"),
        ("你心情好嗎", "tenant3"),
    ];

    let mut handles = vec![];

    for (text, tenant) in &TEST_PAIRS {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            tree_clone.insert_text(text, tenant);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    tree.pretty_print();

    let mut handles = vec![];

    for (text, tenant) in &TEST_PAIRS {
        let tree_clone = Arc::clone(&tree);

        let handle = thread::spawn(move || {
            let (matched_text, matched_tenant) = tree_clone.prefix_match_legacy(text);
            assert_eq!(matched_text, *text);
            assert_eq!(matched_tenant, *tenant);
        });

        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_simple_eviction() {
    let tree = Tree::new();
    let max_size = 5 + NODE_WEIGHT;

    tree.insert_text("hello", "tenant1"); // size 5

    tree.insert_text("hello", "tenant2"); // size 5
    thread::sleep(Duration::from_millis(10));
    tree.insert_text("world", "tenant2"); // size 5, total for tenant2 = 10

    tree.pretty_print();

    let sizes_before = tree.get_used_size_per_tenant();
    assert_eq!(sizes_before.get("tenant1").unwrap(), &(5 + NODE_WEIGHT)); // "hello" = 5
    assert_eq!(
        sizes_before.get("tenant2").unwrap(),
        &(10 + 2 * NODE_WEIGHT) // "hello" + "world" = 10, a node each
    );

    tree.evict_tenant_by_size(max_size);

    tree.pretty_print();

    let sizes_after = tree.get_used_size_per_tenant();
    assert_eq!(*sizes_after.get("tenant1").unwrap_or(&0), 0); // Oldest, evicted
    assert_eq!(sizes_after.get("tenant2").unwrap(), &(5 + NODE_WEIGHT)); // Only "world" remains

    let (matched, tenant) = tree.prefix_match_legacy("world");
    assert_eq!(matched, "world");
    assert_eq!(tenant, "tenant2");
}

#[test]
fn test_advanced_eviction() {
    let tree = Tree::new();

    let max_size: usize = 100;

    let prefixes = ["aqwefcisdf", "iajsdfkmade", "kjnzxcvewqe", "iejksduqasd"];

    for _i in 0..100 {
        for (j, prefix) in prefixes.iter().enumerate() {
            let random_suffix = random_string(10);
            let text = format!("{prefix}{random_suffix}");
            let tenant = format!("tenant{}", j + 1);
            tree.insert_text(&text, &tenant);
        }
    }

    tree.evict_tenant_by_size(max_size);

    let sizes_after = tree.get_used_size_per_tenant();
    let total_after: usize = sizes_after.values().sum();
    assert!(
        total_after <= max_size,
        "Tree total exceeds budget. Total: {total_after}, Limit: {max_size}"
    );
}

#[test]
fn test_concurrent_operations_with_eviction() {
    let tree = Arc::new(Tree::new());
    let mut handles = vec![];
    let test_duration = Duration::from_secs(10);
    let start_time = Instant::now();
    let max_size = 100; // Tree-wide budget

    {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            while start_time.elapsed() < test_duration {
                tree.evict_tenant_by_size(max_size);

                thread::sleep(Duration::from_secs(5));
            }
        });
        handles.push(handle);
    }

    for thread_id in 0..4 {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            let mut rng = rand::rng();
            let tenant = format!("tenant{}", thread_id + 1);
            let prefix = format!("prefix{thread_id}");

            while start_time.elapsed() < test_duration {
                if rng.random_bool(0.7) {
                    let random_len = rng.random_range(3..10);
                    let search_str = format!("{prefix}{}", random_string(random_len));
                    let (_matched, _) = tree.prefix_match_legacy(&search_str);
                } else {
                    let random_len = rng.random_range(5..15);
                    let insert_str = format!("{prefix}{}", random_string(random_len));
                    tree.insert_text(&insert_str, &tenant);
                }

                thread::sleep(Duration::from_millis(rng.random_range(10..100)));
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().unwrap();
    }

    tree.evict_tenant_by_size(max_size);

    let final_sizes = tree.get_used_size_per_tenant();
    println!("Final sizes after test completion: {final_sizes:?}");

    let final_total: usize = final_sizes.values().sum();
    assert!(
        final_total <= max_size,
        "Tree total exceeds budget. Final total: {final_total}, Limit: {max_size}"
    );
}

#[test]
fn test_leaf_of() {
    let tree = Tree::new();

    let leaves_as_strings =
        |leaves: &[TenantId]| -> Vec<String> { leaves.iter().map(|t| t.to_string()).collect() };

    tree.insert_text("hello", "tenant1");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    assert_eq!(leaves_as_strings(&leaves), vec!["tenant1"]);

    tree.insert_text("hello", "tenant2");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    let leaves_str = leaves_as_strings(&leaves);
    assert_eq!(leaves_str.len(), 2);
    assert!(leaves_str.contains(&"tenant1".to_string()));
    assert!(leaves_str.contains(&"tenant2".to_string()));

    tree.insert_text("hi", "tenant1");
    let leaves = Tree::leaf_of(&tree.root.children.get(&'h').unwrap());
    assert!(leaves.is_empty());
}

#[test]
fn test_get_used_size_per_tenant() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");
    tree.insert_text("world", "tenant1");
    let sizes = tree.get_used_size_per_tenant();

    tree.pretty_print();
    println!("{sizes:?}");
    assert_eq!(sizes.get("tenant1").unwrap(), &(10 + 2 * NODE_WEIGHT)); // "hello" + "world"

    tree.insert_text("hello", "tenant2");
    tree.insert_text("help", "tenant2");
    let sizes = tree.get_used_size_per_tenant();

    tree.pretty_print();
    println!("{sizes:?}");
    assert_eq!(sizes.get("tenant1").unwrap(), &(10 + 3 * NODE_WEIGHT));
    assert_eq!(sizes.get("tenant2").unwrap(), &(6 + 3 * NODE_WEIGHT)); // "hello" + "p"

    tree.insert_text("你好", "tenant3");
    let sizes = tree.get_used_size_per_tenant();
    tree.pretty_print();
    println!("{sizes:?}");
    assert_eq!(sizes.get("tenant3").unwrap(), &(2 + NODE_WEIGHT)); // 2 Chinese characters

    tree.pretty_print();
}

#[test]
fn test_prefix_match_tenant() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1"); // tenant1: hello
    tree.insert_text("hello", "tenant2"); // tenant2: hello
    tree.insert_text("hello world", "tenant2"); // tenant2: hello -> world
    tree.insert_text("help", "tenant1"); // tenant1: hel -> p
    tree.insert_text("helicopter", "tenant2"); // tenant2: hel -> icopter

    assert_eq!(tree.prefix_match_tenant("hello", "tenant1"), "hello"); // Full match for tenant1
    assert_eq!(tree.prefix_match_tenant("help", "tenant1"), "help"); // Exclusive to tenant1
    assert_eq!(tree.prefix_match_tenant("hel", "tenant1"), "hel"); // Shared prefix
    assert_eq!(tree.prefix_match_tenant("hello world", "tenant1"), "hello"); // Should stop at tenant1's boundary
    assert_eq!(tree.prefix_match_tenant("helicopter", "tenant1"), "hel"); // Should stop at tenant1's boundary

    assert_eq!(tree.prefix_match_tenant("hello", "tenant2"), "hello"); // Full match for tenant2
    assert_eq!(
        tree.prefix_match_tenant("hello world", "tenant2"),
        "hello world"
    ); // Exclusive to tenant2
    assert_eq!(
        tree.prefix_match_tenant("helicopter", "tenant2"),
        "helicopter"
    ); // Exclusive to tenant2
    assert_eq!(tree.prefix_match_tenant("hel", "tenant2"), "hel"); // Shared prefix
    assert_eq!(tree.prefix_match_tenant("help", "tenant2"), "hel"); // Should stop at tenant2's boundary

    assert_eq!(tree.prefix_match_tenant("hello", "tenant3"), ""); // Non-existent tenant
    assert_eq!(tree.prefix_match_tenant("help", "tenant3"), ""); // Non-existent tenant
}

#[test]
fn test_empty_string_input() {
    let tree = Tree::new();

    tree.insert_text("", "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("");
    assert_eq!(matched, "");
    assert_eq!(tenant, "tenant1");

    tree.insert_text("hello", "tenant2");
    let (matched, tenant) = tree.prefix_match_legacy("");
    assert_eq!(matched, "");
    assert_eq!(tenant, "tenant1");
}

#[test]
fn test_single_character_operations() {
    let tree = Tree::new();

    tree.insert_text("a", "tenant1");
    tree.insert_text("b", "tenant2");
    tree.insert_text("c", "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("a");
    assert_eq!(matched, "a");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("b");
    assert_eq!(matched, "b");
    assert_eq!(tenant, "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("abc");
    assert_eq!(matched, "a");
    assert_eq!(tenant, "tenant1");
}

#[test]
fn test_prefix_is_subset_of_existing() {
    let tree = Tree::new();

    tree.insert_text("application", "tenant1");

    tree.insert_text("app", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("app");
    assert_eq!(matched, "app");
    assert!(tenant == "tenant1" || tenant == "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("application");
    assert_eq!(matched, "application");
    assert_eq!(tenant, "tenant1");

    // Match "apple" - matches "app" + "l" from the child node = "appl"
    // Then 'e' doesn't match 'i' in the remaining suffix, so stops at 4 chars
    let (matched, _tenant) = tree.prefix_match_legacy("apple");
    assert_eq!(matched, "appl");
}

#[test]
fn test_existing_is_prefix_of_new() {
    let tree = Tree::new();

    tree.insert_text("app", "tenant1");

    tree.insert_text("application", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("app");
    assert_eq!(matched, "app");
    assert!(tenant == "tenant1" || tenant == "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("application");
    assert_eq!(matched, "application");
    assert_eq!(tenant, "tenant2");

    let (matched, _tenant) = tree.prefix_match_legacy("applesauce");
    assert_eq!(matched, "appl");
}

#[test]
fn test_prefix_match_with_counts_accuracy() {
    let tree = Tree::new();

    tree.insert_text("hello world", "tenant1");

    let result = tree.match_prefix_with_counts("hello world");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.input_char_count, 11);
    assert_eq!(&*result.tenant, "tenant1");

    let result = tree.match_prefix_with_counts("hello");
    assert_eq!(result.matched_char_count, 5);
    assert_eq!(result.input_char_count, 5);

    let result = tree.match_prefix_with_counts("hello world and more");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.input_char_count, 20);

    let result = tree.match_prefix_with_counts("goodbye");
    assert_eq!(result.matched_char_count, 0);
    assert_eq!(result.input_char_count, 7);
}

#[test]
fn test_prefix_match_with_counts_utf8() {
    let tree = Tree::new();

    tree.insert_text("你好世界呀", "tenant1");

    let result = tree.match_prefix_with_counts("你好世界呀");
    assert_eq!(result.matched_char_count, 5);
    assert_eq!(result.input_char_count, 5);

    let result = tree.match_prefix_with_counts("你好");
    assert_eq!(result.matched_char_count, 2);
    assert_eq!(result.input_char_count, 2);

    tree.insert_text("hello你好", "tenant2");
    let result = tree.match_prefix_with_counts("hello你好世界");
    assert_eq!(result.matched_char_count, 7); // "hello你好" = 7 chars
    assert_eq!(result.input_char_count, 9); // "hello你好世界" = 9 chars
}

#[test]
fn test_split_at_first_character() {
    let tree = Tree::new();

    tree.insert_text("abc", "tenant1");

    tree.insert_text("aXX", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("abc");
    assert_eq!(matched, "abc");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("aXX");
    assert_eq!(matched, "aXX");
    assert_eq!(tenant, "tenant2");

    let (matched, _) = tree.prefix_match_legacy("a");
    assert_eq!(matched, "a");
}

#[test]
fn test_split_at_last_character() {
    let tree = Tree::new();

    tree.insert_text("abcd", "tenant1");

    tree.insert_text("abcX", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("abcd");
    assert_eq!(matched, "abcd");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("abcX");
    assert_eq!(matched, "abcX");
    assert_eq!(tenant, "tenant2");

    let (matched, _) = tree.prefix_match_legacy("abc");
    assert_eq!(matched, "abc");
}

#[test]
fn test_multiple_splits_same_path() {
    let tree = Tree::new();

    tree.insert_text("abcdefgh", "tenant1");
    tree.insert_text("abcdef", "tenant2");
    tree.insert_text("abcd", "tenant3");
    tree.insert_text("ab", "tenant4");

    assert_eq!(tree.prefix_match_legacy("abcdefgh").0, "abcdefgh");
    assert_eq!(tree.prefix_match_legacy("abcdef").0, "abcdef");
    assert_eq!(tree.prefix_match_legacy("abcd").0, "abcd");
    assert_eq!(tree.prefix_match_legacy("ab").0, "ab");
    assert_eq!(tree.prefix_match_legacy("a").0, "a");
}

#[test]
fn test_high_contention_same_prefix() {
    let tree = Arc::new(Tree::new());
    let num_threads = 16;
    let ops_per_thread = 100;
    let mut handles = vec![];

    for thread_id in 0..num_threads {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            let tenant = format!("tenant{thread_id}");
            for i in 0..ops_per_thread {
                let text = format!("shared_prefix_{i}");
                tree.insert_text(&text, &tenant);

                let (matched, _) = tree.prefix_match_legacy(&text);
                assert!(
                    matched.starts_with("shared_prefix_"),
                    "Match should start with shared_prefix_"
                );
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().expect("Thread panicked");
    }

    let sizes = tree.get_used_size_per_tenant();
    assert!(!sizes.is_empty(), "Tree should have entries");
}

#[test]
fn test_ascii_utf8_consistency() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");

    tree.insert_text("你好", "tenant2");

    tree.insert_text("hello你好", "tenant3");

    assert_eq!(tree.prefix_match_legacy("hello").0, "hello");
    assert_eq!(tree.prefix_match_legacy("你好").0, "你好");
    assert_eq!(tree.prefix_match_legacy("hello你好").0, "hello你好");

    let result = tree.match_prefix_with_counts("hello");
    assert_eq!(result.matched_char_count, 5);
    assert_eq!(result.input_char_count, 5);

    let result = tree.match_prefix_with_counts("你好");
    assert_eq!(result.matched_char_count, 2);
    assert_eq!(result.input_char_count, 2);

    let result = tree.match_prefix_with_counts("hello你好");
    assert_eq!(result.matched_char_count, 7);
    assert_eq!(result.input_char_count, 7);
}

#[test]
fn test_emoji_handling() {
    let tree = Tree::new();

    tree.insert_text("hello 👋", "tenant1");
    tree.insert_text("hello 👋🌍", "tenant2");

    let (matched, tenant) = tree.prefix_match_legacy("hello 👋");
    assert_eq!(matched, "hello 👋");
    assert_eq!(tenant, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy("hello 👋🌍");
    assert_eq!(matched, "hello 👋🌍");
    assert_eq!(tenant, "tenant2");

    let result = tree.match_prefix_with_counts("hello 👋");
    assert_eq!(result.matched_char_count, 7);
    assert_eq!(result.input_char_count, 7); // h-e-l-l-o-space-emoji
}

#[test]
fn test_eviction_empty_tree() {
    let tree = Tree::new();

    tree.evict_tenant_by_size(100);

    let sizes = tree.get_used_size_per_tenant();
    assert!(sizes.is_empty());
}

#[test]
fn test_eviction_zero_max_size() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");
    tree.insert_text("world", "tenant1");

    tree.evict_tenant_by_size(0);

    let sizes = tree.get_used_size_per_tenant();
    assert!(
        sizes.is_empty() || sizes.values().all(|&v| v == 0),
        "All tenants should be evicted or have zero size"
    );
}

#[test]
fn test_eviction_single_tenant_all_entries() {
    let tree = Tree::new();

    for i in 0..100 {
        let text = format!("entry{i:03}");
        tree.insert_text(&text, "tenant1");
    }

    let initial_size = *tree.get_used_size_per_tenant().get("tenant1").unwrap();
    assert!(initial_size > 50, "Should have significant size");

    tree.evict_tenant_by_size(50);

    let final_size = *tree.get_used_size_per_tenant().get("tenant1").unwrap_or(&0);
    assert!(
        final_size <= 50,
        "Size {final_size} should be <= 50 after eviction"
    );
}

#[test]
#[traced_test]
fn test_evict_by_size_events_name_no_tenant() {
    let tree = Tree::new();
    tree.insert_text("hello", "tenant-alpha");
    tree.insert_text("world", "tenant-beta");

    tree.evict_tenant_by_size(5);

    assert!(tree.total_char_size() <= 5, "the pass ran");
    assert!(!logs_contain("tenant-alpha") && !logs_contain("tenant-beta"));
}

#[test]
fn test_last_tenant_cache_update() {
    let tree = Tree::new();

    tree.insert_text("hello", "tenant1");

    let (_, tenant) = tree.prefix_match_legacy("hello");
    assert_eq!(tenant, "tenant1");

    tree.insert_text("hello", "tenant2");

    let (matched, _) = tree.prefix_match_legacy("hello");
    assert_eq!(matched, "hello");
}

#[test]
fn test_char_count_consistency_after_operations() {
    let tree = Tree::new();

    let verify_consistency = |tree: &Tree| {
        let maintained = get_maintained_counts(tree);
        let computed = tree.get_used_size_per_tenant();
        assert_eq!(
            maintained, computed,
            "Maintained counts should match computed counts"
        );
    };

    for i in 0..50 {
        tree.insert_text(&format!("prefix{i}"), "tenant1");
        tree.insert_text(&format!("other{i}"), "tenant2");
    }
    verify_consistency(&tree);

    for i in 0..25 {
        tree.insert_text(&format!("prefix{i}"), "tenant2");
    }
    verify_consistency(&tree);

    tree.evict_tenant_by_size(100);
    verify_consistency(&tree);
}

#[test]
fn test_tree_structure_integrity_after_stress() {
    let tree = Arc::new(Tree::new());
    let num_threads = 8;
    let mut handles = vec![];

    for thread_id in 0..num_threads {
        let tree = Arc::clone(&tree);
        let handle = thread::spawn(move || {
            let mut rng = rand::rng();
            let tenant = format!("tenant{thread_id}");

            for _ in 0..200 {
                let op: u8 = rng.random_range(0..10);
                let key = format!("key{}", rng.random_range(0..50));

                match op {
                    0..=6 => {
                        tree.insert_text(&key, &tenant);
                    }
                    7..=8 => {
                        let _ = tree.prefix_match_legacy(&key);
                    }
                    _ => {
                        let _ = tree.match_prefix_with_counts(&key);
                    }
                }
            }
        });
        handles.push(handle);
    }

    for handle in handles {
        handle.join().expect("Thread panicked during stress test");
    }

    let sizes = tree.get_used_size_per_tenant();
    for (tenant, size) in &sizes {
        assert!(*size > 0, "Tenant {tenant} should have positive size");
    }

    let maintained = get_maintained_counts(&tree);
    let computed = tree.get_used_size_per_tenant();
    assert_eq!(
        maintained, computed,
        "Counts should be consistent after stress test"
    );
}

#[test]
fn test_very_long_strings() {
    let tree = Tree::new();

    let long_string: String = (0..10000)
        .map(|i| ((i % 26) as u8 + b'a') as char)
        .collect();

    tree.insert_text(&long_string, "tenant1");

    let (matched, tenant) = tree.prefix_match_legacy(&long_string);
    assert_eq!(matched.len(), long_string.len());
    assert_eq!(tenant, "tenant1");

    let partial = &long_string[..5000];
    let (matched, _) = tree.prefix_match_legacy(partial);
    assert_eq!(matched, partial);
}

#[test]
fn test_many_tenants_same_path() {
    let tree = Tree::new();

    for i in 0..100 {
        tree.insert_text("shared_path", &format!("tenant{i}"));
    }

    let (matched, _) = tree.prefix_match_legacy("shared_path");
    assert_eq!(matched, "shared_path");

    let sizes = tree.get_used_size_per_tenant();
    assert_eq!(sizes.len(), 100, "Should have 100 tenants");
}

#[test]
fn test_special_characters() {
    let tree = Tree::new();

    let test_cases = vec![
        ("hello\nworld", "tenant1"),      // newline
        ("hello\tworld", "tenant2"),      // tab
        ("hello\0world", "tenant3"),      // null byte
        ("hello\u{A0}world", "tenant4"),  // non-breaking space
        ("path/to/file", "tenant5"),      // slashes
        ("query?param=value", "tenant6"), // URL-like
    ];

    for (text, tenant) in &test_cases {
        tree.insert_text(text, tenant);
    }

    for (text, tenant) in &test_cases {
        let (matched, matched_tenant) = tree.prefix_match_legacy(text);
        assert_eq!(matched, *text, "Failed for: {text:?}");
        assert_eq!(matched_tenant, *tenant);
    }
}

#[test]
fn test_snapshot_empty_tree() {
    let tree = Tree::new();
    let snap = tree.snapshot();
    assert_eq!(snap.node_count(), 1);
}

#[test]
fn a_restore_credits_a_tenant_listed_twice_on_a_node_once() {
    let node = |edge: &str, tenants: Vec<(String, u64)>, child_count| SnapshotNode {
        edge: edge.to_string(),
        tenants,
        child_count,
    };
    let listed_twice = vec![("worker-1".to_string(), 1), ("worker-1".to_string(), 2)];
    let snap = TreeSnapshot {
        nodes: vec![node("", Vec::new(), 1), node("hello", listed_twice, 0)],
    };

    let restored = Tree::from_snapshot(&snap);

    assert_eq!(
        restored.get_tenant_char_count(),
        restored.get_used_size_per_tenant(),
        "the kept count equals the walk of the nodes"
    );
}

#[test]
fn a_restore_credits_nothing_for_a_child_that_a_later_child_replaces() {
    let node = |edge: &str, tenant: &str, child_count| SnapshotNode {
        edge: edge.to_string(),
        tenants: vec![(tenant.to_string(), 1)],
        child_count,
    };
    for (replaced, kept) in [("worker-1", "worker-1"), ("worker-1", "worker-2")] {
        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: Vec::new(),
                    child_count: 2,
                },
                node("hello", replaced, 1),
                node(" world", replaced, 0),
                node("help", kept, 0),
            ],
        };

        let restored = Tree::from_snapshot(&snap);

        assert_eq!(
            restored.get_tenant_char_count(),
            restored.get_used_size_per_tenant(),
            "the kept count equals the walk of the nodes ({replaced}, {kept})"
        );
        assert_eq!(
            restored.snapshot().node_count(),
            2,
            "the later child alone stands"
        );
    }
}

#[test]
fn test_snapshot_round_trip_single_entry() {
    let tree = Tree::new();
    tree.insert_text("Hello world", "worker-1");

    let snap = tree.snapshot();
    assert!(snap.node_count() > 0);

    let restored = Tree::from_snapshot(&snap);
    let result = restored.match_prefix_with_counts("Hello world");
    assert_eq!(result.matched_char_count, 11);
    assert_eq!(result.tenant.as_ref(), "worker-1");
}

#[test]
fn test_snapshot_round_trip_shared_prefixes() {
    let tree = Tree::new();
    tree.insert_text("Hello world", "worker-1");
    tree.insert_text("Hello there", "worker-2");
    tree.insert_text("Goodbye", "worker-3");

    let snap = tree.snapshot();

    let restored = Tree::from_snapshot(&snap);

    let r1 = restored.match_prefix_with_counts("Hello world");
    assert_eq!(r1.matched_char_count, 11);
    assert_eq!(r1.tenant.as_ref(), "worker-1");

    let r2 = restored.match_prefix_with_counts("Hello there");
    assert_eq!(r2.matched_char_count, 11);
    assert_eq!(r2.tenant.as_ref(), "worker-2");

    let r3 = restored.match_prefix_with_counts("Goodbye");
    assert_eq!(r3.matched_char_count, 7);
    assert_eq!(r3.tenant.as_ref(), "worker-3");

    assert_eq!(
        restored.get_tenant_char_count(),
        tree.get_tenant_char_count()
    );
}

#[test]
fn test_snapshot_size_vs_flat_ops() {
    let tree = Tree::new();
    let prefix = "A".repeat(10000);
    for i in 0..100 {
        let text = format!("{prefix}_{i}");
        tree.insert_text(&text, &format!("worker-{i}"));
    }

    let snap = tree.snapshot();
    let snap_bytes = snap.to_bytes().unwrap();

    let flat_size: usize = (0..100).map(|i| format!("{prefix}_{i}").len()).sum();

    assert!(
        snap_bytes.len() < flat_size / 2,
        "Snapshot ({} bytes) should be at least 2x smaller than flat ops ({} bytes)",
        snap_bytes.len(),
        flat_size
    );
}

#[test]
fn test_snapshot_bincode_round_trip() {
    let tree = Tree::new();
    tree.insert_text("Hello world", "worker-1");
    tree.insert_text("Hello there", "worker-2");

    let snap = tree.snapshot();
    let bytes = snap.to_bytes().unwrap();
    let restored_snap = TreeSnapshot::from_bytes(&bytes).unwrap();

    let restored = Tree::from_snapshot(&restored_snap);
    let r = restored.match_prefix_with_counts("Hello world");
    assert_eq!(r.matched_char_count, 11);
}

#[test]
fn tree_snapshot_total_edge_bytes_sums_utf8_edge_lengths_across_round_trip() {
    let tree = Tree::new();
    tree.insert_text("hello world", "w1");
    tree.insert_text("hello café", "w2");
    tree.insert_text("日本語", "w1");
    tree.insert_text("🚀✨", "w2");

    // Shared prefix "hello " splits once, leaving six nodes with 20 chars and 32 UTF-8 bytes.
    let expected_bytes =
        "hello ".len() + "world".len() + "café".len() + "日本語".len() + "🚀✨".len();
    assert_eq!(expected_bytes, 32);

    let snapshot = tree.snapshot();
    assert_eq!(snapshot.node_count(), 6);
    assert_eq!(snapshot.total_edge_bytes(), expected_bytes);

    let encoded = snapshot.to_bytes().expect("serialize snapshot");
    let decoded = TreeSnapshot::from_bytes(&encoded).expect("deserialize snapshot");
    assert_eq!(decoded, snapshot);
    assert_eq!(decoded.total_edge_bytes(), expected_bytes);

    let rebuilt = Tree::from_snapshot(&decoded);
    let round_tripped = rebuilt.snapshot();
    assert_eq!(round_tripped.node_count(), 6);
    assert_eq!(round_tripped.total_edge_bytes(), expected_bytes);
    assert_eq!(
        rebuilt
            .match_prefix_with_counts("hello café")
            .matched_char_count,
        10
    );
    assert_eq!(
        rebuilt
            .match_prefix_with_counts("日本語")
            .matched_char_count,
        3
    );
    assert_eq!(
        rebuilt.match_prefix_with_counts("🚀✨").matched_char_count,
        2
    );
}

#[test]
fn test_merge_disjoint_trees() {
    let tree1 = Tree::new();
    tree1.insert_text("Hello", "worker-1");

    let tree2 = Tree::new();
    tree2.insert_text("Goodbye", "worker-2");

    let snap2 = tree2.snapshot();
    tree1.merge_snapshot(&snap2);

    let r1 = tree1.match_prefix_with_counts("Hello");
    assert_eq!(r1.matched_char_count, 5);

    let r2 = tree1.match_prefix_with_counts("Goodbye");
    assert_eq!(r2.matched_char_count, 7);
    assert_eq!(r2.tenant.as_ref(), "worker-2");
}

#[test]
fn merge_keeps_a_remote_edge_that_shares_only_its_first_char_with_a_local_child() {
    let local = Tree::new();
    local.insert_text("Hello world", "w1");
    local.insert_text("Hello there", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello wonder", "w2");

    local.merge_tree(&remote);

    let wonder = local.match_prefix_with_counts("Hello wonder");
    assert_eq!(wonder.matched_char_count, 12);
    assert_eq!(wonder.tenant.as_ref(), "w2");
    let world = local.match_prefix_with_counts("Hello world");
    assert_eq!(world.matched_char_count, 11);
    assert_eq!(world.tenant.as_ref(), "w1");
    let counts = local.get_tenant_char_count();
    assert_eq!(
        counts["w2"],
        12 + 3 * NODE_WEIGHT,
        "w2 owns `Hello ` + `wo` + `nder`"
    );
    assert_eq!(
        counts["w1"],
        16 + 4 * NODE_WEIGHT,
        "w1 owns `Hello ` + `wo` + `rld` + `there`"
    );
}

#[test]
fn merge_keeps_the_children_of_a_remote_edge_that_is_a_prefix_of_a_local_edge() {
    let local = Tree::new();
    local.insert_text("Hello world", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello world", "w2");
    remote.insert_text("Hello there", "w2");

    local.merge_tree(&remote);

    let there = local.match_prefix_with_counts("Hello there");
    assert_eq!(there.matched_char_count, 11);
    assert_eq!(there.tenant.as_ref(), "w2");
    let world = local.match_prefix_with_counts("Hello world");
    assert_eq!(world.matched_char_count, 11);
    let counts = local.get_tenant_char_count();
    assert_eq!(
        counts["w2"],
        16 + 3 * NODE_WEIGHT,
        "w2 owns `Hello ` + `world` + `there`"
    );
    assert_eq!(
        counts["w1"],
        11 + 2 * NODE_WEIGHT,
        "w1 owns `Hello ` + `world`"
    );

    let local = Tree::new();
    local.insert_text("Hello world", "w1");
    local.insert_text("Hello there", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello wonder", "w2");
    remote.insert_text("Hello wombat", "w2");

    local.merge_tree(&remote);

    for text in ["Hello wonder", "Hello wombat"] {
        let r = local.match_prefix_with_counts(text);
        assert_eq!(r.matched_char_count, 12, "{text} is kept below `wo`");
        assert_eq!(r.tenant.as_ref(), "w2");
    }
    let counts = local.get_tenant_char_count();
    assert_eq!(
        counts["w2"],
        16 + 4 * NODE_WEIGHT,
        "w2 owns `Hello ` + `wo` + `nder` + `mbat`"
    );
    assert_eq!(
        counts["w1"],
        16 + 4 * NODE_WEIGHT,
        "w1 owns `Hello ` + `wo` + `rld` + `there`"
    );
}

#[test]
fn merge_grafts_or_joins_a_remote_remainder_below_a_local_child() {
    let local = Tree::new();
    local.insert_text("Hello there", "w1");
    local.insert_text("Hello you", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello world", "w2");

    local.merge_tree(&remote);

    let world = local.match_prefix_with_counts("Hello world");
    assert_eq!(world.matched_char_count, 11);
    assert_eq!(world.tenant.as_ref(), "w2");
    assert_eq!(
        local.get_tenant_char_count()["w2"],
        11 + 2 * NODE_WEIGHT,
        "w2 owns `Hello ` + `world`"
    );

    let local = Tree::new();
    local.insert_text("Hello world", "w1");
    local.insert_text("Hello there", "w1");
    let remote = Tree::new();
    remote.insert_text("Hello world", "w2");

    local.merge_tree(&remote);

    let world = local.match_prefix_with_counts("Hello world");
    assert_eq!(world.matched_char_count, 11);
    assert!(
        world.matched_tenants.iter().any(|t| t.as_ref() == "w2"),
        "w2 is on `world`"
    );
    let counts = local.get_tenant_char_count();
    assert_eq!(
        counts["w2"],
        11 + 2 * NODE_WEIGHT,
        "w2 owns `Hello ` + `world`, each once"
    );
    assert_eq!(counts["w1"], 16 + 3 * NODE_WEIGHT);
}

#[test]
fn test_merge_overlapping_trees() {
    let tree1 = Tree::new();
    tree1.insert_text("Hello world", "worker-1");

    let tree2 = Tree::new();
    tree2.insert_text("Hello there", "worker-2");

    let snap2 = tree2.snapshot();
    tree1.merge_snapshot(&snap2);

    let r1 = tree1.match_prefix_with_counts("Hello world");
    assert_eq!(r1.matched_char_count, 11);

    let r2 = tree1.match_prefix_with_counts("Hello there");
    assert_eq!(r2.matched_char_count, 11);
    assert_eq!(r2.tenant.as_ref(), "worker-2");
}

#[test]
fn test_iter_entries_empty_tree() {
    let tree = Tree::new();
    let entries: Vec<_> = tree.iter_entries().collect();
    assert!(entries.is_empty());
}

#[test]
fn test_iter_entries_single_insert() {
    let tree = Tree::new();
    tree.insert_text("hello", "worker-1");
    let entries: Vec<_> = tree
        .iter_entries()
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t).collect::<Vec<_>>()))
        .collect();
    let leaf = entries
        .iter()
        .find(|(p, _)| p == "hello")
        .expect("leaf with tenants");
    assert_eq!(leaf.1.len(), 1);
    assert_eq!(leaf.1[0].as_ref(), "worker-1");
}

#[test]
fn test_iter_entries_pre_order_and_split_nodes() {
    let tree = Tree::new();
    tree.insert_text("Hello world", "w1");
    tree.insert_text("Hello there", "w2");

    let paths: Vec<String> = tree.iter_entries().map(|(p, _)| p).collect();
    assert_eq!(paths, vec!["", "Hello ", "Hello there", "Hello world"],);
}

#[test]
fn test_iter_entries_round_trips_via_snapshot() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w1");
    tree.insert_text("alpha-beta", "w2");
    tree.insert_text("zulu", "w3");

    let mut from_iter: Vec<(String, Vec<String>)> = tree
        .iter_entries()
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    from_iter.sort();

    let restored = Tree::from_snapshot(&tree.snapshot());
    let mut from_restored: Vec<(String, Vec<String>)> = restored
        .iter_entries()
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    from_restored.sort();

    assert_eq!(from_iter, from_restored);
}

#[test]
fn test_iter_entries_preserves_utf8_paths() {
    let tree = Tree::new();
    tree.insert_text("你好世界", "w1");
    tree.insert_text("你好朋友", "w2");

    let mut paths: Vec<String> = tree.iter_entries().map(|(p, _)| p).collect();
    paths.sort();
    assert_eq!(paths, vec!["", "你好", "你好世界", "你好朋友"]);
}

#[test]
fn test_iter_entries_reconstructs_full_path_after_mid_walk_split() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w0");
    tree.insert_text("hello", "w1");

    let mut iter = tree.iter_entries();
    let first = iter.next().expect("root entry");
    assert_eq!(first.0, "");
    let second = iter.next().expect("alpha entry");
    assert_eq!(second.0, "alpha");

    tree.insert_text("help", "w2");

    let remaining: Vec<(String, Vec<String>)> = iter
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    assert!(
        remaining
            .iter()
            .any(|(p, ts)| p == "hello" && ts == &["w1"]),
        "resumed walk must emit full 'hello' path after split, got: {remaining:?}"
    );
    assert!(
        !remaining.iter().any(|(p, _)| p == "lo"),
        "resumed walk must never emit contracted edge suffix 'lo', got: {remaining:?}"
    );
}

#[test]
fn iter_entries_truncates_shared_path_across_splits_and_deep_chains() {
    let tree = Tree::new();
    tree.insert_text("aaabbb", "w0");
    tree.insert_text("aaabbbccc", "w1");
    tree.insert_text("aaabbbddd", "w2");
    tree.insert_text("aaazzz", "w3");

    let mut iter = tree.iter_entries();
    for (path, _) in iter.by_ref() {
        if path == "aaabbbccc" {
            break;
        }
    }

    tree.insert_text("aa", "w4");
    tree.insert_text("aaabbbdde", "w5");

    let remaining: Vec<String> = iter.map(|(p, _)| p).collect();
    assert!(
        remaining.iter().any(|p| p == "aaabbbddd"),
        "resumed walk must rebuild full 'aaabbbddd' path after split, got: {remaining:?}"
    );
    assert!(
        remaining.iter().any(|p| p == "aaazzz"),
        "resumed walk must truncate path back to 'aaa' before sibling 'zzz', got: {remaining:?}"
    );
    assert!(
        !remaining.iter().any(|p| p == "d" || p == "zzz"),
        "resumed walk must never emit contracted edge suffixes, got: {remaining:?}"
    );

    let deep = Tree::new();
    let depth = 200;
    let full = "ab".repeat(depth);
    for step in (1..=depth).rev() {
        deep.insert_text(&full[..step * 2], "w0");
    }
    let mut deep_iter = deep.iter_entries();
    let mut count = 0;
    for (path, _) in deep_iter.by_ref() {
        count += 1;
        if path.len() == full.len() {
            break;
        }
    }
    assert_eq!(count, depth + 1, "expected root plus {depth} depth nodes");
    assert_eq!(
        deep_iter.stack.len(),
        depth,
        "all {depth} parent frames should still be stacked at the leaf"
    );
    assert_eq!(
        deep_iter.path.len(),
        full.len(),
        "single shared buffer should hold only the leaf path length"
    );
    assert!(
        size_of::<EntryFrame>() <= size_of::<(NodeRef, usize, u64, std::vec::IntoIter<NodeRef>)>(),
        "EntryFrame must store only scalars, not an owned String"
    );
}

#[test]
fn iter_entries_skips_detached_and_replaced_queued_children() {
    let tree = Tree::new();
    tree.insert_text("hello", "w0");
    tree.insert_text("help", "w1");

    let mut iter = tree.iter_entries();
    let mut saw_hello = false;
    for (path, _) in iter.by_ref() {
        if path == "hello" {
            saw_hello = true;
            break;
        }
    }
    assert!(saw_hello, "iterator must reach 'hello' first");
    assert!(
        iter.stack
            .last()
            .is_some_and(|frame| frame.remaining_children.len() == 1),
        "'p' must still be queued on the paused 'hel' frame"
    );

    let hel = Arc::clone(tree.root.children.get(&'h').unwrap().value());
    let replacement = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("p".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&hel))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&hel) as usize),
        last_tenant: RwLock::new(Some(intern_tenant("w2"))),
        path_hash: AtomicU64::new(0),
    });
    replacement
        .tenant_last_access_time
        .insert(intern_tenant("w2"), 2);
    hel.children.insert('p', replacement);

    let remaining: Vec<(String, Vec<String>)> = iter
        .map(|(p, ts)| (p, ts.into_iter().map(|(t, _)| t.to_string()).collect()))
        .collect();
    assert!(
        remaining.is_empty(),
        "iterator must skip detached/replaced queued child 'p', got: {remaining:?}"
    );
}

#[test]
fn iter_entries_releases_root_when_exhausted_while_active_iter_outlives_tree() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w0");

    let root_weak = Arc::downgrade(&tree.root);
    let mut active = tree.iter_entries();
    assert!(active.next().is_some(), "yield root entry while active");

    let mut exhausted = tree.iter_entries();
    while exhausted.next().is_some() {}
    assert!(exhausted.root.is_none());
    assert!(exhausted.stack.is_empty());

    drop(tree);
    assert!(
        root_weak.upgrade().is_some(),
        "active iterator must keep tree root alive until exhausted"
    );

    drop(active);
    assert!(
        root_weak.upgrade().is_none(),
        "once active iterators are dropped or exhausted, tree root must drop"
    );
}

#[test]
fn entries_iter_skips_subtrees_detached_by_clear() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w1");
    tree.insert_text("beta", "w1");
    let mut iter = tree.iter_entries();
    assert_eq!(iter.next().expect("root entry").0, "");
    assert_eq!(iter.next().expect("first child").0, "alpha");

    tree.clear();
    assert!(
        iter.next().is_none(),
        "paused iterator must skip children detached by clear()"
    );

    tree.insert_text("gamma/left/a", "w1");
    tree.insert_text("gamma/left/b", "w1");
    tree.insert_text("gamma/right", "w1");
    let mut deep_iter = tree.iter_entries();
    assert_eq!(deep_iter.next().expect("root").0, "");
    assert_eq!(deep_iter.next().expect("prefix 1").0, "gamma/");
    assert_eq!(deep_iter.next().expect("prefix 2").0, "gamma/left/");
    assert_eq!(deep_iter.next().expect("first deep leaf").0, "gamma/left/a");
    tree.clear();
    assert!(
        deep_iter.next().is_none(),
        "paused deep iterator must skip descendants detached by clear()"
    );
}

#[test]
fn clear_advances_epoch_after_wiping_root_so_concurrent_iter_sees_no_stale_root() {
    let tree = Tree::new();
    tree.insert_text("alpha", "w1");
    let mut captured: Option<EntriesIter> = None;
    // The iterator is captured after `root.children.clear()` and before
    // `root.tenant_last_access_time.clear()`; advancing `clear_epoch` at the end of `clear_inner`
    // must suppress the staged root entry.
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

#[test]
fn entries_iter_skips_branch_replaced_by_concurrent_merge_and_guards_utf8_prefix() {
    let tree = Tree::new();
    tree.insert_text("hello", "w0");
    tree.insert_text("help", "w1");

    let mut iter = tree.iter_entries();
    let mut saw_hello = false;
    for (path, _) in iter.by_ref() {
        if path == "hello" {
            saw_hello = true;
            break;
        }
    }
    assert!(saw_hello);

    let live_tree = Tree::new();
    live_tree.insert_text("aaabbb", "w0");
    live_tree.insert_text("aaabbbccc", "w1");
    live_tree.insert_text("aaabbbddd", "w2");
    let mut live_iter = live_tree.iter_entries();
    for (path, _) in live_iter.by_ref() {
        if path == "aaabbbccc" {
            break;
        }
    }
    live_tree.merge_tree(&Tree::new());
    let epoch_after = live_tree.merge_epoch.load(Ordering::Acquire);
    let next_entry = live_iter.next().expect("surviving sibling");
    assert_eq!(next_entry.0, "aaabbbddd");
    assert_eq!(
        live_iter
            .stack
            .last()
            .expect("parked frame")
            .verified_merge_epoch,
        epoch_after,
        "revalidated frame must record the completed merge epoch for fast-path reuse"
    );

    // Drops root's `'h'` branch and then merges, which bumps `merge_epoch`, as a concurrent
    // `merge_tree` would; the parked `hel` frame still owns its old `'p'` child.
    let remote = Tree::new();
    remote.insert_text("zzz", "w2");
    tree.root.children.remove(&'h');
    tree.merge_tree(&remote);

    let remaining: Vec<String> = iter.map(|(p, _)| p).collect();
    assert!(
        remaining.is_empty(),
        "iterator must skip descendants of a branch replaced during merge_tree, got: {remaining:?}"
    );

    let utf8_tree = Tree::new();
    utf8_tree.insert_text("你好世界", "w0");
    utf8_tree.insert_text("你好朋友", "w1");
    let mut utf8_iter = utf8_tree.iter_entries();
    for (path, _) in utf8_iter.by_ref() {
        if path == "你好世界" {
            break;
        }
    }
    utf8_iter.path = "你".to_string();
    let rest: Vec<String> = utf8_iter.map(|(p, _)| p).collect();
    assert_eq!(rest, vec!["你好朋友"]);

    let mut utf8_boundary_iter = utf8_tree.iter_entries();
    for (path, _) in utf8_boundary_iter.by_ref() {
        if path == "你好世界" {
            break;
        }
    }
    utf8_boundary_iter.path = "a你你好".to_string();
    assert!(utf8_boundary_iter.path.len() > 6 && !utf8_boundary_iter.path.is_char_boundary(6));
    let boundary_rest: Vec<String> = utf8_boundary_iter.map(|(p, _)| p).collect();
    assert_eq!(boundary_rest, vec!["你好朋友"]);
}

fn assert_fused_matches_pair(ops: &[(&str, &str)]) {
    let pair = Tree::new();
    let fused = Tree::new();
    for (text, tenant) in ops {
        let r_pair = pair.match_prefix_with_counts(text);
        pair.insert_text(text, tenant);

        let r_fused = fused.match_and_insert(text, tenant);

        assert_eq!(
            r_pair.matched_char_count, r_fused.matched_char_count,
            "matched_char_count mismatch for tenant {tenant}"
        );
        assert_eq!(
            r_pair.input_char_count, r_fused.input_char_count,
            "input_char_count mismatch"
        );
        assert_eq!(
            r_pair.tenant.as_ref(),
            r_fused.tenant.as_ref(),
            "matched tenant mismatch for input {text:?}"
        );
    }
    assert_eq!(
        pair.get_tenant_char_count(),
        fused.get_tenant_char_count(),
        "tenant char counts diverged between pair and fused"
    );
}

#[test]
fn test_string_match_and_insert_equiv_basic() {
    assert_fused_matches_pair(&[
        ("hello world", "w1"), // fresh leaf
        ("hello world", "w1"), // exact re-insert (full match, loop-end)
        ("hello there", "w2"), // shared "hello " prefix -> split
        ("hello", "w3"),       // prefix of "hello " split node
    ]);
}

#[test]
fn test_string_match_and_insert_equiv_deep_chain() {
    assert_fused_matches_pair(&[
        ("abcdef", "w1"),    // leaf "abcdef"
        ("abcxyz", "w2"),    // split -> "abc" + "def"/"xyz"
        ("abcdefghi", "w1"), // full-match "abc"+"def", then append "ghi"
        ("abcdefghi", "w3"), // full-match whole chain for a new tenant
    ]);
}

#[test]
fn test_string_match_and_insert_equiv_empty_and_unicode() {
    assert_fused_matches_pair(&[
        ("", "w1"),         // empty text -> tenant attached at root
        ("你好世界", "w1"), // multi-byte fresh
        ("你好朋友", "w2"), // multi-byte shared-prefix split
    ]);
}

#[test]
fn test_string_match_and_insert_with_select_and_skip() {
    let text = "the quick brown fox";

    let via_with = Tree::new();
    let r = via_with.match_and_insert_with(text, |_| Some("w1"));
    let pair = Tree::new();
    let r2 = pair.match_prefix_with_counts(text);
    pair.insert_text(text, "w1");
    assert_eq!(r.matched_char_count, r2.matched_char_count);
    assert_eq!(
        via_with.get_tenant_char_count(),
        pair.get_tenant_char_count()
    );

    let tree = Tree::new();
    tree.insert_text(text, "w1");
    let before = tree.get_tenant_char_count();
    let r = tree.match_and_insert_with(text, |_| None);
    assert_eq!(r.matched_char_count, text.chars().count());
    assert_eq!(
        tree.get_tenant_char_count(),
        before,
        "None selection must not insert"
    );
}

#[test]
fn test_evict_by_size_shared_budget_lru_tenants() {
    let tree = Tree::new();

    let leaf = 10 + NODE_WEIGHT;
    for t in 0..8 {
        tree.insert_text(&format!("{t}aaaaaaaaa"), &format!("tenant{t}"));
    }
    assert_eq!(tree.total_char_size(), 8 * leaf);

    tree.evict_tenant_by_size(4 * leaf);

    assert!(tree.total_char_size() <= 4 * leaf);
    let sizes = tree.get_used_size_per_tenant();
    for t in 0..4 {
        assert_eq!(
            *sizes.get(&format!("tenant{t}")).unwrap_or(&0),
            0,
            "tenant{t} (LRU) should be evicted"
        );
    }
    for t in 4..8 {
        assert_eq!(
            *sizes.get(&format!("tenant{t}")).unwrap(),
            leaf,
            "tenant{t} should survive"
        );
    }
}

#[test]
fn test_evict_by_size_under_budget_is_noop() {
    let tree = Tree::new();
    for t in 0..4 {
        tree.insert_text(&format!("{t}aaaaaaaaa"), &format!("tenant{t}"));
    }
    let counts_before = tree.get_tenant_char_count();
    let total = 4 * (10 + NODE_WEIGHT);
    assert_eq!(tree.total_char_size(), total);

    tree.evict_tenant_by_size(total);
    tree.evict_tenant_by_size(usize::MAX);

    assert_eq!(tree.get_tenant_char_count(), counts_before);
    assert_eq!(tree.total_char_size(), total);
    assert_eq!(tree.get_used_size_per_tenant(), counts_before);
    for t in 0..4 {
        let text = format!("{t}aaaaaaaaa");
        let (matched, tenant) = tree.prefix_match_legacy(&text);
        assert_eq!(matched, text);
        assert_eq!(tenant, format!("tenant{t}"));
    }
}

#[test]
fn test_total_count_consistent_with_tenant_sum() {
    fn assert_consistent(tree: &Tree) {
        let sum: usize = tree.get_tenant_char_count().values().sum();
        assert_eq!(
            tree.total_char_size(),
            sum,
            "total must equal per-tenant sum"
        );
    }

    let tree = Tree::new();
    assert_consistent(&tree);

    tree.insert_text("apple", "tenant1");
    tree.insert_text("application", "tenant2");
    tree.insert_text("apple", "tenant1");
    tree.match_and_insert("banana", "tenant3");
    tree.match_and_insert_with("bandana", |_| Some("tenant1"));
    tree.match_and_insert_with("cucumber", |_| None);
    assert_consistent(&tree);

    tree.evict_by_tenant(&Arc::from("tenant1"), 3);
    assert_consistent(&tree);

    tree.evict_tenant_by_size(8);
    assert_consistent(&tree);
    assert!(tree.total_char_size() <= 8);

    tree.remove_tenant_all(&Arc::from("tenant2"));
    assert_consistent(&tree);

    let restored = Tree::from_snapshot(&tree.snapshot());
    assert_consistent(&restored);

    let other = Tree::new();
    other.insert_text("delta", "tenant9");
    tree.merge_tree(&other);
    assert_consistent(&tree);

    tree.evict_tenant_by_size(usize::MAX);
    assert_consistent(&tree);
    tree.clear();
    assert_consistent(&tree);
    assert_eq!(tree.total_char_size(), 0);
}

#[test]
fn test_concurrent_match_and_insert_count_and_route_integrity() {
    const N_PREFIXES: usize = 8;
    const N_THREADS: usize = 8;
    const ITERS: usize = 3000;
    const HEAD_STEP: usize = 8;
    const TAIL_LEN: usize = 5;

    let prefixes: Vec<String> = (0..N_PREFIXES)
        .map(|j| {
            let mut s = "a".repeat(HEAD_STEP * (j + 1));
            let tail = char::from(b'b' + j as u8);
            s.extend(std::iter::repeat_n(tail, TAIL_LEN));
            s
        })
        .collect();
    let tenants: Vec<String> = (0..N_PREFIXES).map(|j| format!("t{j}")).collect();
    let lens: Vec<usize> = prefixes.iter().map(|p| p.chars().count()).collect();

    let tree = Arc::new(Tree::new());
    let prefixes = Arc::new(prefixes);
    let tenants = Arc::new(tenants);

    let handles: Vec<_> = (0..N_THREADS)
        .map(|t| {
            let tree = Arc::clone(&tree);
            let prefixes = Arc::clone(&prefixes);
            let tenants = Arc::clone(&tenants);
            thread::spawn(move || {
                for i in 0..ITERS {
                    let j = (t + i) % N_PREFIXES;
                    if t % 2 == 0 {
                        let tn = tenants[j].as_str();
                        tree.match_and_insert_with(&prefixes[j], |_| Some(tn));
                    } else {
                        tree.match_and_insert(&prefixes[j], tenants[j].as_str());
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("worker panicked (deadlock/corruption)");
    }

    let counts = tree.get_tenant_char_count();
    for j in 0..N_PREFIXES {
        let expected = lens[j] + (j + 2).min(N_PREFIXES) * NODE_WEIGHT;
        let actual = counts.get(&tenants[j]).copied().unwrap_or(0);
        assert_eq!(
            actual, expected,
            "tenant {} count diverged under concurrency: expected {expected}, got {actual}",
            tenants[j]
        );
    }

    for j in 0..N_PREFIXES {
        let r = tree.match_prefix_with_counts(&prefixes[j]);
        assert_eq!(
            r.matched_char_count, lens[j],
            "prefix {j} not fully cached after concurrent stress (route loss)"
        );
    }
}

#[test]
fn test_remove_tenant_all_purges_tenant_and_keeps_others() {
    let tree = Tree::new();
    tree.insert_text("hello world", "tenant1");
    tree.insert_text("hello there", "tenant2");

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(!tree.get_tenant_char_count().contains_key("tenant1"));
    assert!(!tree.root.tenant_last_access_time.contains_key("tenant1"));

    assert_eq!(tree.root.children.len(), 1);
    let split = Arc::clone(tree.root.children.iter().next().unwrap().value());
    assert_eq!(split.text.read().as_str(), "hello ");
    assert_eq!(split.children.len(), 1);

    let r = tree.match_prefix_with_counts("hello there");
    assert_eq!(r.matched_char_count, "hello there".chars().count());
    assert_eq!(r.tenant.as_ref(), "tenant2");
}

#[test]
fn test_remove_tenant_all_prunes_unrelated_subtrees() {
    let tree = Tree::new();
    tree.insert_text("a-target", "target");
    for depth in 1..=64 {
        tree.insert_text(&format!("z{}", "x".repeat(depth)), "other");
    }

    let tenant = Arc::from("target");
    let mut nodes = Vec::new();
    Tree::collect_tenant_nodes_pruned(&tree.root, &tenant, &mut nodes);

    assert_eq!(nodes.len(), 1);

    tree.remove_tenant_all(&tenant);
    assert!(!tree.get_tenant_char_count().contains_key("target"));
    assert_eq!(
        tree.match_prefix_with_counts(&format!("z{}", "x".repeat(64)))
            .matched_char_count,
        65
    );
}

#[test]
fn test_remove_tenant_all_falls_back_after_non_prefix_closed_eviction() {
    let snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("tenant1".to_string(), 1), ("tenant2".to_string(), 1)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "appl".to_string(),
                tenants: vec![("tenant2".to_string(), 1)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "e".to_string(),
                tenants: vec![("tenant1".to_string(), 2)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "ication".to_string(),
                tenants: vec![("tenant2".to_string(), 2)],
                child_count: 0,
            },
        ],
    };
    let tree = Tree::from_snapshot(&snap);
    let t1: TenantId = Arc::from("tenant1");

    let mut pruned = Vec::new();
    Tree::collect_tenant_nodes_pruned(&tree.root, &t1, &mut pruned);
    assert!(pruned.is_empty());
    assert_eq!(tree.tenant_char_size(&t1), 1 + NODE_WEIGHT);

    tree.remove_tenant_all(&t1);

    assert!(!tree.get_tenant_char_count().contains_key("tenant1"));
    assert!(!tree.get_used_size_per_tenant().contains_key("tenant1"));
    assert_eq!(
        tree.total_char_size(),
        "application".len() + 2 * NODE_WEIGHT
    );
    assert_eq!(
        tree.match_prefix_with_counts("application")
            .matched_char_count,
        "application".chars().count()
    );
    assert!(!tree
        .root
        .children
        .get(&'a')
        .unwrap()
        .children
        .contains_key(&'e'));
}

#[test]
fn test_remove_tenant_all_sole_owner_detaches_subtree() {
    let tree = Tree::new();
    tree.insert_text("solo", "tenant1");
    tree.insert_text("solo prefix chain", "tenant1");
    assert!(!tree.root.children.is_empty());

    tree.remove_tenant_all(&Arc::from("tenant1"));

    assert!(tree.root.children.is_empty());
    assert!(!tree.get_tenant_char_count().contains_key("tenant1"));
    let r = tree.match_prefix_with_counts("solo prefix chain");
    assert_eq!(r.matched_char_count, 0);
}

fn reachable_chars(tree: &Tree, tenant: &str) -> usize {
    let mut total = 0;
    let mut stack: Vec<NodeRef> = tree
        .root
        .children
        .iter()
        .map(|c| Arc::clone(c.value()))
        .collect();
    while let Some(node) = stack.pop() {
        if node.tenant_last_access_time.contains_key(tenant) {
            total += node.text.read().char_count() + NODE_WEIGHT;
        }
        for child in &node.children {
            stack.push(Arc::clone(child.value()));
        }
    }
    total
}

fn path_nodes(tree: &Tree, text: &str) -> Vec<NodeRef> {
    let mut nodes = Vec::new();
    let mut current = Arc::clone(&tree.root);
    let mut remaining = text;
    while let Some(first_char) = remaining.chars().next() {
        let child = Arc::clone(current.children.get(&first_char).expect("edge").value());
        let node_text = child.text.read().as_str().to_string();
        assert!(
            remaining.starts_with(&node_text),
            "node {node_text:?} must cover the start of {remaining:?}"
        );
        remaining = &remaining[node_text.len()..];
        nodes.push(Arc::clone(&child));
        current = child;
    }
    nodes
}

#[test]
fn test_match_and_insert_with_detached_path_node_keeps_count_reachable() {
    let tree = Tree::new();
    let prefix = "shared system prompt";
    let w1 = intern_tenant("w1");
    tree.insert_text(prefix, "w1"); // one node; w1 is its only tenant
    assert_eq!(path_nodes(&tree, prefix).len(), 1);

    let text = format!("{prefix}, then a user turn");

    let result = tree.match_and_insert_with(&text, |matched| {
        assert_eq!(matched.matched_char_count, prefix.chars().count());
        assert_eq!(matched.tenant.as_ref(), "w1");
        tree.evict_tenant_by_size(0);
        assert!(
            tree.root.children.is_empty(),
            "the eviction detaches the emptied node"
        );
        assert_eq!(tree.tenant_char_size(&w1), 0);
        Some("w1")
    });
    assert_eq!(result.matched_char_count, prefix.chars().count());

    let reachable = reachable_chars(&tree, "w1");
    assert_eq!(
        tree.tenant_char_size(&w1),
        reachable,
        "w1's count must equal the chars it holds on reachable nodes"
    );
    assert_eq!(tree.total_char_size(), reachable);
    let cached = tree.match_prefix_with_counts(&text);
    assert_eq!(
        cached.matched_char_count,
        text.chars().count(),
        "the prompt must be cached for w1"
    );
    assert_eq!(cached.tenant.as_ref(), "w1");
}

/// One thread cannot part the two replay steps, so `select` lays the state by hand: the eviction
/// detaches the node and the tenant is put back on it.
#[test]
fn test_match_and_insert_with_splices_no_suffix_under_a_detached_node() {
    let tree = Tree::new();
    let prefix = "shared system prompt";
    let w1 = intern_tenant("w1");
    tree.insert_text(prefix, "w1");
    let node = path_nodes(&tree, prefix).pop().expect("one node");
    let text = format!("{prefix}, then a user turn");

    tree.match_and_insert_with(&text, |_| {
        tree.evict_tenant_by_size(0);
        assert!(
            tree.root.children.is_empty(),
            "the eviction detaches the emptied node"
        );
        node.tenant_last_access_time.insert(w1.clone(), 0);
        Some("w1")
    });

    assert!(
        node.children.is_empty(),
        "the suffix hangs under the detached node"
    );
    assert_eq!(
        tree.tenant_char_size(&w1),
        reachable_chars(&tree, "w1"),
        "w1's count must equal the chars it holds on reachable nodes"
    );
    let cached = tree.match_prefix_with_counts(&text);
    assert_eq!(
        cached.matched_char_count,
        text.chars().count(),
        "the prompt must be cached for w1"
    );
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
    const WORDS: [&str; 6] = ["aa", "ab", "ac", "ba", "bb", "ca"];
    const WORD_CHARS: usize = 2;
    const MAX_WORDS: u64 = 4;
    const REQUESTS: usize = 2_000;

    let names: Vec<String> = (0..TENANTS).map(|i| format!("w{i}")).collect();
    let tree = Tree::new();
    let mut rng = 0x5EED_u64;
    for request in 0..REQUESTS {
        let words = 1 + (next(&mut rng) % MAX_WORDS) as usize;
        let mut prompt = String::with_capacity(words * WORD_CHARS);
        for _ in 0..words {
            prompt.push_str(WORDS[(next(&mut rng) % WORDS.len() as u64) as usize]);
        }
        let route = &names[(next(&mut rng) % TENANTS as u64) as usize];
        let victim = intern_tenant(&names[(next(&mut rng) % TENANTS as u64) as usize]);
        let budget = (next(&mut rng) % 5) as usize * (WORD_CHARS + NODE_WEIGHT);
        let eviction = next(&mut rng) % 4;

        tree.match_and_insert_with(&prompt, |_| {
            match eviction {
                0 => tree.evict_by_tenant(&victim, budget),
                1 => tree.evict_tenant_by_size(budget * TENANTS),
                2 => tree.remove_tenant_all(&victim),
                _ => {}
            }
            Some(route.as_str())
        });

        for name in &names {
            assert_eq!(
                tree.tenant_char_size(&intern_tenant(name)),
                reachable_chars(&tree, name),
                "request {request}: {name}'s count vs the chars it holds on reachable nodes"
            );
        }
        assert_eq!(
            tree.total_char_size(),
            tree.get_tenant_char_count().values().sum::<usize>(),
            "request {request}: total vs the per-tenant sum"
        );
        assert_eq!(
            tree.match_prefix_with_counts(&prompt).matched_char_count,
            prompt.chars().count(),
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

fn hashed_nodes(tree: &Tree) -> Vec<(String, NodeRef)> {
    fn walk(node: &NodeRef, path: &mut String, out: &mut Vec<(String, NodeRef)>) {
        for child in &node.children {
            let child = child.value();
            let edge = child.text.read().as_str().to_string();
            path.push_str(&edge);
            if child.path_hash.load(Ordering::Relaxed) != 0 {
                out.push((path.clone(), Arc::clone(child)));
            }
            walk(child, path, out);
            path.truncate(path.len() - edge.len());
        }
    }
    let mut out = Vec::new();
    if tree.root.path_hash.load(Ordering::Relaxed) != 0 {
        out.push((String::new(), Arc::clone(&tree.root)));
    }
    walk(&tree.root, &mut String::new(), &mut out);
    out
}

fn assert_hashes_name_live_nodes(tree: &Tree) {
    let nodes = hashed_nodes(tree);
    assert_eq!(
        tree.hashed.len(),
        nodes.len(),
        "one entry per hashed node, no stale entry"
    );
    for (path, node) in &nodes {
        let hash = node.path_hash.load(Ordering::Relaxed);
        assert_eq!(
            hash,
            crate::hash_node_path(path),
            "the hash is the path's own"
        );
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
    let tree = Tree::new();
    let hash = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", hash);
    assert_eq!(tree.hashed_paths(), 1);

    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + NODE_WEIGHT);
    let matched = tree.match_prefix_with_counts("hello world");
    assert_eq!(matched.matched_char_count, 11);
    assert!(matched.matched_tenants.iter().any(|t| &**t == "t2"));

    assert!(!tree.insert_tenant_by_hash(crate::hash_node_path("hello there"), "t2"));
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + NODE_WEIGHT);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_plain_insert_records_no_hash() {
    let tree = Tree::new();
    tree.insert_text("hello world", "t1");
    tree.match_and_insert("hello world", "t2");
    tree.match_and_insert_with_hash("hello world", None, |_| Some("t3"));
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(crate::hash_node_path("hello world"), "t4"));
}

#[test]
fn the_fused_walk_records_the_hash_at_the_node_the_path_ends_at() {
    let tree = Tree::new();
    let (a, b, c) = ("hello world", "hello there", "hello");
    let (ha, hb, hc) = (
        crate::hash_node_path(a),
        crate::hash_node_path(b),
        crate::hash_node_path(c),
    );
    tree.match_and_insert_with_hash(a, Some(ha), |_| Some("t1"));
    tree.match_and_insert_with_hash(b, Some(hb), |_| Some("t1"));
    tree.match_and_insert_with_hash(c, Some(hc), |_| Some("t1"));
    tree.match_and_insert_with_hash(a, Some(ha), |_| Some("t2"));
    tree.match_and_insert_with_hash(b, None, |_| Some("t2"));
    assert_eq!(tree.hashed_paths(), 3);
    assert_hashes_name_live_nodes(&tree);

    for hash in [ha, hb, hc] {
        assert!(tree.insert_tenant_by_hash(hash, "t3"));
    }
    // The first split lands after the space, the second (for `c`) before it.
    assert_eq!(tree.tenant_char_size(&tenant("t3")), 16 + 4 * NODE_WEIGHT);
}

#[test]
fn a_split_leaves_the_hash_on_the_node_that_keeps_the_path() {
    let tree = Tree::new();
    let hash = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", hash);
    tree.insert_text("hello there", "t1");
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + 2 * NODE_WEIGHT);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn eviction_forgets_a_hash_with_its_node_oldest_first() {
    let tree = Tree::new();
    let older = crate::hash_node_path("alpha path");
    let newer = crate::hash_node_path("bravo path");
    tree.insert_text_with_hash("alpha path", "t1", older);
    tree.insert_text_with_hash("bravo path", "t1", newer);

    tree.evict_tenant_by_size(10 + NODE_WEIGHT);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(older, "t2"));
    assert!(tree.insert_tenant_by_hash(newer, "t2"));
    assert_hashes_name_live_nodes(&tree);

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(newer, "t3"));
}

#[test]
fn a_node_handed_a_second_hash_keeps_the_newer_one_only() {
    let tree = Tree::new();
    let older = crate::hash_node_path("hello world");
    let newer = crate::hash_node_path("hello world?");
    tree.insert_text_with_hash("hello world", "t1", older);
    tree.insert_text_with_hash("hello world", "t1", newer);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(older, "t2"));
    assert!(tree.insert_tenant_by_hash(newer, "t2"));
    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
}

#[test]
fn a_repaired_path_leaves_a_requests_hash_in_place_and_names_an_unnamed_node() {
    let tree = Tree::new();
    let request = crate::hash_node_path("hello world?");
    let repair = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", request);
    tree.insert_text_with_hash_unless_named("hello world", "t2", repair);
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_char_size(&tenant("t2")), 11 + NODE_WEIGHT);
    assert!(tree.insert_tenant_by_hash(request, "t3"));
    assert!(!tree.insert_tenant_by_hash(repair, "t3"));

    tree.insert_text("other text", "t1");
    tree.insert_text_with_hash_unless_named(
        "other text",
        "t2",
        crate::hash_node_path("other text"),
    );
    assert_eq!(tree.hashed_paths(), 2);
    assert!(tree.insert_tenant_by_hash(crate::hash_node_path("other text"), "t3"));
}

#[test]
fn a_repair_that_loses_the_claim_to_the_same_hash_keeps_the_shared_entry() {
    let tree = Tree::new();
    let hash = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", hash);
    let (_, node) = hashed_nodes(&tree)
        .pop()
        .expect("the request named the node");
    tree.claim_unless_named(&node, hash);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(hash, "t2"));
    assert_hashes_name_live_nodes(&tree);

    let other = crate::hash_node_path("other text");
    tree.claim_unless_named(&node, other);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(other, "t3"));
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn an_eviction_pass_drops_an_entry_whose_node_is_gone() {
    let tree = Tree::new();
    tree.insert_text_with_hash("hello", "t1", crate::hash_node_path("hello"));
    tree.hashed.insert(7, Weak::new());
    assert_eq!(tree.hashed_paths(), 2);
    tree.evict_tenant_by_size(0);
    assert_eq!(tree.hashed_paths(), 0);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_working_set_within_the_budget_keeps_every_hash() {
    let tree = Tree::new();
    let paths: Vec<String> = (0..20)
        .map(|i| format!("conversation {i}: {}", "x".repeat(50)))
        .collect();
    for path in &paths {
        tree.insert_text_with_hash(path, "t1", crate::hash_node_path(path));
    }
    tree.evict_tenant_by_size(tree.total_char_size());
    assert_eq!(tree.hashed_paths(), 20);
    for path in &paths {
        assert!(tree.insert_tenant_by_hash(crate::hash_node_path(path), "t2"));
    }
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn re_inserting_a_path_keeps_one_entry() {
    let tree = Tree::new();
    let hash = crate::hash_node_path("same text");
    for who in ["t1", "t2", "t1"] {
        tree.insert_text_with_hash("same text", who, hash);
    }
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert!(tree.insert_tenant_by_hash(hash, "t3"));
    assert_eq!(tree.hashed_paths(), 1);
    assert_eq!(tree.tenant_char_size(&tenant("t3")), 9 + NODE_WEIGHT);
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn a_multi_byte_path_reads_back_as_its_own_text() {
    let tree = Tree::new();
    let (a, b) = ("héllo wörld ✓", "héllo wörms ✗");
    tree.insert_text_with_hash(a, "t1", crate::hash_node_path(a));
    tree.insert_text_with_hash(b, "t1", crate::hash_node_path(b));
    assert!(tree.insert_tenant_by_hash(crate::hash_node_path(a), "t2"));
    assert_eq!(
        tree.tenant_char_size(&tenant("t2")),
        a.chars().count() + 2 * NODE_WEIGHT
    );
    let matched = tree.match_prefix_with_counts(a);
    assert_eq!(matched.matched_char_count, a.chars().count());
    assert!(matched.matched_tenants.iter().any(|t| &**t == "t2"));
    assert_hashes_name_live_nodes(&tree);
}

#[test]
fn removing_a_tenant_everywhere_forgets_the_hashes_of_the_nodes_it_empties() {
    let tree = Tree::new();
    tree.insert_text_with_hash("only mine", "t1", crate::hash_node_path("only mine"));
    tree.insert_text_with_hash("shared text", "t1", crate::hash_node_path("shared text"));
    tree.insert_text("shared text", "t2");
    tree.remove_tenant_all(&tenant("t1"));
    assert_eq!(tree.hashed_paths(), 1);
    assert!(!tree.insert_tenant_by_hash(crate::hash_node_path("only mine"), "t3"));
    assert!(tree.insert_tenant_by_hash(crate::hash_node_path("shared text"), "t3"));
    assert_hashes_name_live_nodes(&tree);
    tree.clear();
    assert_eq!(tree.hashed_paths(), 0);
}

#[test]
fn hashes_name_live_nodes_through_random_inserts_and_evictions() {
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    let mut rng = StdRng::seed_from_u64(1377);
    let heads = ["alpha", "beta", "gamma", "delta"];
    let mut pool: Vec<String> = Vec::new();
    for conversation in 0..60 {
        let mut text = String::new();
        for turn in 0..5 {
            let words = "w".repeat(1 + (conversation * 7 + turn) % 40);
            text.push_str(&format!(
                "{} turn {turn} of {conversation}: {words} ",
                heads[conversation % 4]
            ));
            pool.push(text.clone());
        }
    }
    let tenants = ["t1", "t2", "t3", "t4"];
    let tree = Tree::new();
    for _ in 0..20_000 {
        let text = &pool[rng.random_range(0..pool.len())];
        let who = tenants[rng.random_range(0..tenants.len())];
        match rng.random_range(0..10) {
            0 => {
                tree.evict_tenant_by_size(rng.random_range(0..4_000));
                assert_hashes_name_live_nodes(&tree);
            }
            1 | 2 => {
                if tree.insert_tenant_by_hash(crate::hash_node_path(text), who) {
                    assert_eq!(
                        tree.match_prefix_with_counts(text).matched_char_count,
                        text.chars().count()
                    );
                }
            }
            3 => tree.insert_text(text, who),
            4..=6 => tree.insert_text_with_hash(text, who, crate::hash_node_path(text)),
            _ => {
                tree.match_and_insert_with_hash(text, Some(crate::hash_node_path(text)), |_| {
                    Some(who)
                });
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
fn the_empty_text_names_nothing() {
    let tree = Tree::new();
    let empty = crate::hash_node_path("");
    tree.insert_text_with_hash("", "t1", empty);
    tree.insert_text_with_hash_unless_named("", "t1", empty);
    tree.match_and_insert_with_hash("", Some(empty), |_| Some("t1"));
    assert_eq!(tree.hashed_paths(), 0);
    assert!(!tree.insert_tenant_by_hash(empty, "t2"));

    let named = crate::hash_node_path("hello world");
    tree.insert_text_with_hash("hello world", "t1", named);
    assert_eq!(tree.hashed_paths(), 1);
    assert!(tree.insert_tenant_by_hash(named, "t2"));
    assert_hashes_name_live_nodes(&tree);
}

fn byte_wise_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

#[test]
fn the_block_scan_counts_the_bytes_the_byte_wise_scan_counted() {
    let text: Vec<u8> = (0..40u8).map(|i| b'a' + i % 26).collect();
    assert_scan_is_byte_wise(&text, 0..=text.len());
}

fn assert_scan_is_byte_wise(text: &[u8], lengths: impl Iterator<Item = usize> + Clone) {
    for len_a in lengths.clone() {
        for len_b in lengths.clone() {
            let (a, b) = (&text[..len_a], &text[..len_b]);
            assert_eq!(
                common_byte_prefix(a, b),
                byte_wise_prefix(a, b),
                "{len_a} {len_b}"
            );
            for at in 0..len_a.min(len_b) {
                let mut b = b.to_vec();
                b[at] = b'#';
                assert_eq!(common_byte_prefix(a, &b), at, "{len_a} {len_b} {at}");
                assert_eq!(common_byte_prefix(&b, a), at, "{len_a} {len_b} {at}");
            }
        }
    }
}

#[test]
fn the_scans_count_whole_characters_around_the_word_edges() {
    let cases: [(char, char, char); 6] = [
        ('é', 'è', 'z'),
        ('中', '丮', 'é'),
        ('😀', '😁', '中'),
        ('中', '乐', 'é'),
        ('😀', '𐀀', '中'),
        ('😀', '🙀', '中'),
    ];
    for (wide, near, other) in cases {
        for lead in 0..=8 {
            for count in 0..=12 {
                let a: Vec<char> = std::iter::repeat_n('a', lead)
                    .chain(std::iter::repeat_n(wide, count))
                    .collect();
                for at in 0..=a.len() {
                    for replacement in [Some(near), Some(other), None] {
                        let mut b = a.clone();
                        match replacement {
                            Some(c) if at < b.len() => b[at] = c,
                            Some(_) => {}
                            None => b.truncate(at),
                        }
                        let (a, b): (String, String) = (a.iter().collect(), b.iter().collect());
                        let chars = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
                        let bytes: usize = a.chars().take(chars).map(char::len_utf8).sum();
                        let case =
                            format!("{wide:?} lead {lead} count {count} at {at} {replacement:?}");
                        assert_eq!(shared_prefix_count(&a, &b), chars, "{case}");
                        assert_eq!(shared_prefix_count(&b, &a), chars, "{case}");
                        assert_eq!(shared_prefix_len(&a, &b), (chars, bytes), "{case}");
                        assert_eq!(shared_prefix_len(&b, &a), (chars, bytes), "{case}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_match_counts_the_input_on_every_way_a_walk_stops() {
    let tree = Tree::new();
    let texts = [
        "hello world",
        "hello there",
        "help me",
        "héllo wörld",
        "héllo wörlds",
        "你好世界呀",
        "你好世界吗",
        "😀😀😁 face",
        "😀😀😂 face",
    ];
    for (i, text) in texts.iter().enumerate() {
        tree.insert_text(text, &format!("tenant-{i}"));
    }
    let probes = [
        "hello world",
        "hello",
        "hel",
        "hello worlds and more",
        "goodbye",
        "hello worse",
        "héllo wörld",
        "héllo wö",
        "héllo wörldly",
        "héllo w0rld",
        "h",
        "",
        "你好世界呀",
        "你好",
        "你好世界呀呀",
        "你好世",
        "你不好",
        "😀😀😁 face",
        "😀😀",
        "😀😀😁 faces",
        "😀😀🙂",
        "😀",
    ];
    for probe in probes {
        let result = tree.match_prefix_with_counts(probe);
        let longest_common_prefix = texts
            .iter()
            .map(|text| {
                text.chars()
                    .zip(probe.chars())
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .max()
            .unwrap();
        assert_eq!(result.input_char_count, probe.chars().count(), "{probe:?}");
        assert_eq!(
            result.matched_char_count, longest_common_prefix,
            "{probe:?}"
        );
    }
}

#[test]
fn the_fused_walk_counts_whole_nodes_of_wide_characters_in_characters() {
    // Full-node matches reuse cached `char_count()` instead of rescanning.
    // Probes cross 2-, 3-, or 4-byte whole nodes before ending, missing a child,
    // or stopping mid-node; byte counts would overstate both character counts.
    let tree = Tree::new();
    let texts = [
        "héllo wörld",
        "héllo wörlds",
        "你好世界呀",
        "你好世界吗",
        "😀😀😁 face",
        "😀😀😂 face",
    ];
    for (i, text) in texts.iter().enumerate() {
        tree.insert_text(text, &format!("tenant-{i}"));
    }
    let probes = [
        "héllo wörld",
        "héllo wörlds",
        "héllo wörlds and more",
        "héllo wörldly",
        "你好世界",
        "你好世界呀",
        "你好世界呀呀",
        "你好世界们",
        "😀😀😁 face",
        "😀😀😁 f",
        "😀😀😁 fast",
        "😀😀🙂",
    ];
    for probe in probes {
        let result = tree.match_and_insert_with(probe, |_| None);
        let longest_common_prefix = texts
            .iter()
            .map(|text| {
                text.chars()
                    .zip(probe.chars())
                    .take_while(|(a, b)| a == b)
                    .count()
            })
            .max()
            .unwrap();
        assert_eq!(result.input_char_count, probe.chars().count(), "{probe:?}");
        assert_eq!(
            result.matched_char_count, longest_common_prefix,
            "{probe:?}"
        );
    }
}

#[test]
fn the_fused_walk_counts_a_stop_inside_a_node_in_characters() {
    // Partial stops count the shared byte prefix in `counted_prefix`; byte
    // counts overstate `matched_char_count`. Multi-byte `near` differs only in
    // the last UTF-8 byte (mid-char); `lead` shifts stops across 8-byte edges.
    for (wide, near) in [('a', 'b'), ('é', 'è'), ('中', '丮'), ('😀', '😁')] {
        for lead in 0..=8 {
            let tree = Tree::new();
            let lead_text = "x".repeat(lead);
            let stem = format!("{lead_text}{wide}{wide}{wide}");
            let texts = [
                format!("{stem}p{wide}{wide}{wide}q"),
                format!("{stem}r{wide}{wide}{wide}s"),
            ];
            tree.insert_text(&texts[0], "t1");
            tree.insert_text(&texts[1], "t2");
            let probes = [
                String::new(),
                // Inside the first node, `stem`.
                format!("{lead_text}{wide}{wide}"),
                format!("{lead_text}{wide}{near}{wide}"),
                format!("{lead_text}{wide}{wide}z"),
                // Inside a node under it.
                format!("{stem}p"),
                format!("{stem}p{wide}{wide}"),
                format!("{stem}p{wide}{near}{wide}q"),
                format!("{stem}p{wide}{wide}{wide}z"),
            ];
            for probe in &probes {
                let case = format!("{wide:?} lead {lead} probe {probe:?}");
                let result = tree.match_and_insert_with(probe, |_| None);
                let longest_common_prefix = texts
                    .iter()
                    .map(|text| {
                        text.chars()
                            .zip(probe.chars())
                            .take_while(|(a, b)| a == b)
                            .count()
                    })
                    .max()
                    .unwrap();
                assert_eq!(result.input_char_count, probe.chars().count(), "{case}");
                assert_eq!(result.matched_char_count, longest_common_prefix, "{case}");
            }
        }
    }
}

#[test]
fn the_walks_advance_to_the_character_boundary_the_scan_found() {
    // Entries that end on two-, three- and four-byte characters after a lead
    // of up to a word of ASCII, so the advance past an entry lands on a
    // boundary at and across the eight-byte edges; a second entry splits
    // after the wide run and a third inside it. The insert descent, the
    // routing match and the per-tenant match advance by the byte offset the
    // scan found: the matched counts, the tenants and the entries' texts read
    // back as the character-wise advance gave them, and a re-insert of the
    // first entry under a new tenant descends through full matches only.
    for (wide, near) in [('é', 'è'), ('中', '丮'), ('😀', '😁')] {
        for lead in 0..=8 {
            for count in 1..=10 {
                let tree = Tree::new();
                let head: String = std::iter::repeat_n('a', lead)
                    .chain(std::iter::repeat_n(wide, count))
                    .collect();
                let first = format!("{head}-first");
                let second = format!("{head}-second");
                let mut inside: Vec<char> = head.chars().collect();
                *inside.last_mut().unwrap() = near;
                let inside: String = inside.into_iter().collect();
                tree.insert_text(&first, "t1");
                tree.insert_text(&second, "t2");
                tree.insert_text(&inside, "t3");
                let head_chars = lead + count;
                let case = format!("{wide:?} lead {lead} count {count}");

                let result = tree.match_prefix_with_counts(&first);
                assert_eq!(result.matched_char_count, head_chars + 6, "{case}");
                assert_eq!(result.input_char_count, head_chars + 6, "{case}");
                assert_eq!(result.tenant.as_ref(), "t1", "{case}");
                let result = tree.match_prefix_with_counts(&format!("{head}-sec"));
                assert_eq!(result.matched_char_count, head_chars + 4, "{case}");
                assert_eq!(result.input_char_count, head_chars + 4, "{case}");
                let result = tree.match_prefix_with_counts(&inside);
                assert_eq!(result.matched_char_count, head_chars, "{case}");
                assert_eq!(result.tenant.as_ref(), "t3", "{case}");
                let result = tree.match_prefix_with_counts(&head);
                assert_eq!(result.matched_char_count, head_chars, "{case}");
                assert_eq!(result.input_char_count, head_chars, "{case}");

                assert_eq!(tree.prefix_match_tenant(&second, "t2"), second, "{case}");
                assert_eq!(tree.prefix_match_tenant(&first, "t1"), first, "{case}");
                assert_eq!(tree.prefix_match_tenant(&inside, "t3"), inside, "{case}");

                tree.insert_text(&first, "t4");
                assert_eq!(tree.prefix_match_tenant(&first, "t4"), first, "{case}");

                let mut paths: Vec<String> = tree.iter_entries().map(|(path, _)| path).collect();
                paths.sort();
                let common: String = head.chars().take(head_chars - 1).collect();
                let shared = format!("{head}-");
                let mut expected: Vec<String> =
                    vec![String::new(), common, shared, first, second, inside];
                expected.sort();
                expected.dedup();
                assert_eq!(paths, expected, "{case}");
            }
        }
    }
}

#[test]
fn the_block_scan_skips_whole_chunks_and_finds_the_byte_after_them() {
    let text: Vec<u8> = (0..200u8).map(|i| b'a' + i % 26).collect();
    let lengths = [
        0, 1, 7, 8, 9, 31, 32, 33, 40, 63, 64, 65, 72, 95, 96, 97, 127, 128, 129, 136, 191, 192,
        193, 200,
    ];
    assert_scan_is_byte_wise(&text, lengths.into_iter());
}

#[test]
fn test_remove_tenant_all_beside_inserts_keeps_texts_counted() {
    let tree = Tree::new();
    let purged = tenant("tenant1");
    let written = AtomicUsize::new(0);
    let done = AtomicBool::new(false);
    let tail = "x".repeat(63);
    thread::scope(|scope| {
        scope.spawn(|| {
            // The supplementary planes: a million chars, none a surrogate.
            for first in (0x1_0000..0x10_0000).filter_map(char::from_u32) {
                if done.load(Ordering::Relaxed) {
                    break;
                }
                tree.match_and_insert(&format!("{first}{tail}"), "tenant1");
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
            if tree.tenant_char_size(&purged) < 500 * (64 + NODE_WEIGHT) {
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

    let standing: usize = tree
        .iter_entries()
        .filter(|(text, _)| !text.is_empty())
        .map(|(text, _)| text.chars().count() + NODE_WEIGHT)
        .sum();
    let counted = tree.tenant_char_size(&purged);
    assert!(
        counted >= standing,
        "{standing} stand in the tree, {counted} are counted"
    );
}

#[test]
fn a_removal_beside_a_split_leaves_no_count_without_a_node() {
    let tree = Tree::new();
    let purged = tenant("tenant1");
    tree.insert_text("aaaaaaaabbbbbbbb", "tenant1");
    let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
    let entered = AtomicBool::new(false);
    let until = Instant::now() + Duration::from_secs(60);

    thread::scope(|scope| {
        let held = node.text.read();
        scope.spawn(|| tree.insert_text("aaaaaaaa", "tenant2"));
        while node.text.try_read().is_some() {
            assert!(Instant::now() < until, "the split never asked to write");
            thread::yield_now();
        }
        scope.spawn(|| {
            entered.store(true, Ordering::Relaxed);
            let taken = tree.remove_tenant_from_node(&node, &purged);
            tree.sub_tenant_chars(&purged, taken);
        });
        // The split is let go once the ownership left, as it does where the
        // helper takes it ahead of the guard, or 50 ms into the helper's wait.
        while !entered.load(Ordering::Relaxed) {
            thread::yield_now();
        }
        let waited = Instant::now() + Duration::from_millis(50);
        while node.tenant_last_access_time.contains_key("tenant1") && Instant::now() < waited {
            thread::yield_now();
        }
        drop(held);
    });

    assert_eq!(node.text.read().char_count(), 8);
    tree.remove_tenant_all(&purged);
    assert!(
        !tree.tenant_char_count.contains_key("tenant1"),
        "{} chars are counted for a tenant no node names",
        tree.tenant_char_size(&purged)
    );
}

#[test]
fn an_insert_splits_an_edge_without_walking_it() {
    for unit in ["a", "\u{4e2d}"] {
        let tree = Tree::new();
        let long = unit.repeat(4096);
        tree.insert_text(&long, "tenant1");
        let mut fork = unit.repeat(2048);
        fork.push('b');

        SPLIT_WALK_CHARS.set(0);
        let found = tree.match_and_insert(&fork, "tenant2");
        assert_eq!(found.matched_char_count, 2048, "unit {unit:?}");
        assert_eq!(
            SPLIT_WALK_CHARS.get(),
            0,
            "the split of a {unit:?} edge walked its chars to find the cut"
        );

        assert_eq!(
            tree.match_prefix_with_counts(&long).matched_char_count,
            4096
        );
        assert_eq!(
            tree.match_prefix_with_counts(&fork).matched_char_count,
            2049
        );
    }
}

#[test]
fn test_present_tenant_writes_no_root_row() {
    let written = || crate::common::TENANT_ROW_WRITES.with(|writes| writes.get());
    let tree = Tree::new();
    let text = "one text long enough to stand as a path of the tree";
    let before = written();

    tree.insert_text(text, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "a new tenant takes its two root rows"
    );
    tree.insert_text(text, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "the plain insert of a present tenant writes no row"
    );
    tree.match_and_insert(text, "row-count-tenant-a");
    assert_eq!(
        written() - before,
        2,
        "the fused insert of a present tenant writes no row"
    );
    tree.match_and_insert(text, "row-count-tenant-b");
    assert_eq!(
        written() - before,
        4,
        "the fused insert of a new tenant takes its two rows"
    );
    tree.insert_text(text, "row-count-tenant-b");
    assert_eq!(
        written() - before,
        4,
        "a tenant the fused insert entered writes no row again"
    );
}

#[test]
fn dropping_the_tree_leaves_a_held_entry_its_children() {
    let tree = Tree::new();
    for text in ["aaa", "aa", "a"] {
        tree.insert_text(text, "w0");
    }
    let first = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let middle = Arc::clone(first.children.get(&'a').unwrap().value());
    drop(first);
    let leaf = Arc::downgrade(middle.children.get(&'a').unwrap().value());

    drop(tree);
    assert_eq!(middle.children.len(), 1, "a held entry keeps its children");
    assert!(leaf.upgrade().is_some());

    drop(middle);
    assert!(leaf.upgrade().is_none(), "the last owner frees the rest");
}

#[test]
fn entry_by_hash_returns_path_and_tenants_for_live_hash() {
    let tree = Tree::new();
    let text = "hello prefix path";
    let hash = crate::hash_node_path(text);
    assert!(tree.entry_by_hash(0).is_none());
    assert!(tree.entry_by_hash(hash).is_none());

    tree.insert_text_with_hash(text, "http://w1:8000", hash);
    tree.insert_text("hello other path", "http://w2:8000");

    let (found_text, tenants) = tree.entry_by_hash(hash).expect("hashed path exists");
    assert_eq!(found_text, text);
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

    tree.insert_text_with_hash("cleared path", "http://w3:8000", 77);
    assert!(tree.entry_by_hash(77).is_some());
    tree.clear();
    assert!(tree.entry_by_hash(77).is_none());
}

#[test]
fn path_from_root_status_distinguishes_live_detached_replaced_and_retry_exhausted() {
    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    let leaf = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Found("alpha".to_string())
    );

    tree.insert_text("alps", "t2");
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Found("alpha".to_string())
    );

    let old_split = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let replacement = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("apex".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    tree.root.children.insert('a', replacement);
    assert_eq!(
        path_from_root_status(
            &tree.root,
            &old_split,
            &tree.active_merges,
            &tree.merge_epoch
        ),
        PathLookup::Detached
    );
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Detached
    );

    let iter_tree = Tree::new();
    iter_tree.insert_text("alpha/first", "t1");
    iter_tree.insert_text("alpha/second", "t2");
    let mut iter = iter_tree.iter_entries();
    for (path, _) in iter.by_ref() {
        if path == "alpha/first" {
            break;
        }
    }
    iter_tree.merge_tree(&Tree::new());
    PATH_LOOKUP_RETRY_OVERRIDE.with(|cell| cell.set(Some(0)));
    let remaining: Vec<String> = iter.map(|(p, _)| p).collect();
    assert_eq!(
        remaining,
        vec!["alpha/second"],
        "retry exhaustion on parked frame revalidation must not discard queued live siblings"
    );
}

#[test]
fn path_from_root_status_does_not_confirm_detach_while_merge_is_active() {
    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    let leaf = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    // Simulates a merge Case 3 split between reparenting `leaf` and inserting it into
    // `split_node.children`; with `active_merges > 0` the lookup must report `RetryExhausted`, not
    // `Detached`.
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("al".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    *leaf.parent.write() = Some(Arc::downgrade(&split_node));
    leaf.parent_ptr
        .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
    *leaf.text.write() = NodeText::new("pha".to_string());

    tree.active_merges.fetch_add(1, Ordering::AcqRel);
    PATH_LOOKUP_RETRY_OVERRIDE.with(|cell| cell.set(Some(1)));
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::RetryExhausted,
        "a half-linked merge split must not be confirmed detached while a merge is active"
    );
    tree.active_merges.fetch_sub(1, Ordering::AcqRel);
    assert_eq!(
        path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch),
        PathLookup::Detached
    );
}

#[test]
fn attach_counted_drops_zero_row_only_when_off_root() {
    let tenant_key = intern_tenant("http://attach-counted-race:8000");

    let mut dropped = false;
    for _ in 0..64 {
        let tree = Tree::new();
        tree.insert_text("hello", "http://attach-counted-other:8000");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        tree.tenant_char_count.insert(tenant_key.clone().into(), 0);
        let entered = AtomicBool::new(false);

        thread::scope(|scope| {
            let guard = tree.tenant_char_count.get_mut(&tenant_key).unwrap();
            scope.spawn(|| {
                entered.store(true, Ordering::Release);
                tree.attach_counted(&node, &tenant_key, 10);
            });
            while !entered.load(Ordering::Acquire) {
                thread::yield_now();
            }
            for _ in 0..64 {
                thread::yield_now();
            }
            node.tenant_last_access_time.insert(tenant_key.clone(), 1);
            drop(guard);
        });

        assert_eq!(tree.total_char_size(), "hello".len() + NODE_WEIGHT);
        if !tree.tenant_char_count.contains_key(&tenant_key) {
            dropped = true;
            break;
        }
    }
    assert!(dropped, "zero row must be dropped when tenant is off root");

    let mut kept = false;
    for _ in 0..64 {
        let tree = Tree::new();
        tree.insert_text("hello", "http://attach-counted-other:8000");
        let node = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        tree.root
            .tenant_last_access_time
            .insert(tenant_key.clone(), 0);
        let entered = AtomicBool::new(false);

        thread::scope(|scope| {
            let guard = tree.tenant_char_count.entry(tenant_key.clone().into());
            scope.spawn(|| {
                entered.store(true, Ordering::Release);
                tree.attach_counted(&node, &tenant_key, 10);
            });
            while !entered.load(Ordering::Acquire) {
                thread::yield_now();
            }
            for _ in 0..64 {
                thread::yield_now();
            }
            node.tenant_last_access_time.insert(tenant_key.clone(), 1);
            drop(guard);
        });

        assert_eq!(tree.total_char_size(), "hello".len() + NODE_WEIGHT);
        if tree.tenant_char_count.get(&tenant_key).map(|v| *v) == Some(0) {
            kept = true;
            break;
        }
    }
    assert!(kept, "zero row must stay when tenant is still on root");
}

#[test]
fn root_bitset_handles_overflow_removal_eviction_and_clear() {
    let tree = Tree::new();
    let names: Vec<String> = (0..70)
        .map(|i| format!("http://str-root-bitset-{i}:8000"))
        .collect();
    let mut overflow_idx = None;
    for (i, name) in names.iter().enumerate() {
        tree.insert_text(&format!("prompt-{i}"), name);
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

    tree.remove_tenant_all(&target_id);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(!tree.tenant_char_count.contains_key(&target_key));

    tree.match_and_insert(&format!("prompt-{idx}"), target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.tenant_char_count.contains_key(&target_key));

    tree.evict_tenant_by_size(0);
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.root_tenants.contains(target_key.slot()));

    assert_eq!(tree.remove_tenant_from_node(&tree.root, &target_id), 0);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.root.tenant_last_access_time.contains_key(&target_key));

    tree.match_and_insert(&format!("prompt-{idx}"), target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));

    tree.drop_count_at_zero(&target_id);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.tenant_char_count.contains_key(&target_key));

    tree.evict_by_tenant(&target_id, 0);
    tree.drop_count_at_zero(&target_id);
    assert!(!tree.root_tenants.contains(target_key.slot()));
    assert!(!tree.tenant_char_count.contains_key(&target_key));

    tree.insert_text(&format!("prompt-{idx}"), target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    tree.clear();
    assert!(!tree.root_tenants.contains(target_key.slot()));
    tree.insert_text(&format!("prompt-{idx}"), target_name);
    assert!(tree.root_tenants.contains(target_key.slot()));
    assert!(tree.root.tenant_last_access_time.contains_key(&target_key));
    assert!(tree.tenant_char_count.contains_key(&target_key));
}

#[test]
fn node_parent_is_and_stale_parent_ptr_retries_probe() {
    let tree = Tree::new();
    tree.insert_text("abcdef", "stale-w");
    let child = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    assert!(node_parent_is(&child, &tree.root));
    assert!(!node_parent_is(&child, &child));

    let fresh_key = intern_tenant("fresh-w");
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("abc".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(Some(fresh_key.clone())),
        path_hash: AtomicU64::new(0),
    });
    split_node.tenant_last_access_time.insert(fresh_key, 1);

    let result = thread::scope(|scope| {
        let mut text_guard = child.text.write();
        let reader = scope.spawn(|| tree.match_and_insert_with("abcdef", |_| Some("stale-w")));
        while Arc::strong_count(&child) < 3 {
            thread::yield_now();
        }
        split_node.children.insert('d', Arc::clone(&child));
        *child.parent.write() = Some(Arc::downgrade(&split_node));
        child
            .parent_ptr
            .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
        *text_guard = NodeText::new("def".to_string());
        tree.root.children.insert('a', Arc::clone(&split_node));
        drop(text_guard);
        reader.join().unwrap()
    });
    assert_eq!(result.matched_char_count, 6);
    assert_eq!(result.tenant.as_ref(), "stale-w");
    assert!(node_parent_is(&split_node, &tree.root));
    assert!(node_parent_is(&child, &split_node));
    assert!(!node_parent_is(&child, &tree.root));

    let restored = Tree::from_snapshot(&tree.snapshot());
    assert_eq!(
        restored
            .match_prefix_with_counts("abcdef")
            .matched_char_count,
        6
    );
    let merged = Tree::new();
    merged.insert_text("abxy", "w1");
    merged.merge_tree(&restored);
    assert_eq!(
        merged.match_prefix_with_counts("abcdef").matched_char_count,
        6
    );
    assert_eq!(
        merged.match_prefix_with_counts("abxy").matched_char_count,
        4
    );
}

fn assert_reciprocal_merge_result(a: &Tree, b: &Tree) {
    assert_eq!(a.match_prefix_with_counts("ab").matched_char_count, 2);
    assert_eq!(b.match_prefix_with_counts("ab").matched_char_count, 2);
    let a_counts = a.get_tenant_char_count();
    let b_counts = b.get_tenant_char_count();
    assert_eq!(a_counts, a.get_used_size_per_tenant());
    assert_eq!(b_counts, b.get_used_size_per_tenant());
    for i in 0..8 {
        assert_eq!(
            a_counts.get(&format!("ta-{i}")),
            Some(&(3 + 3 * NODE_WEIGHT))
        );
        assert_eq!(
            a_counts.get(&format!("tb-{i}")),
            Some(&(2 + 2 * NODE_WEIGHT))
        );
        assert_eq!(
            b_counts.get(&format!("ta-{i}")),
            Some(&(3 + 3 * NODE_WEIGHT))
        );
        assert_eq!(
            b_counts.get(&format!("tb-{i}")),
            Some(&(2 + 2 * NODE_WEIGHT))
        );
    }
    for (name, tree, counts) in [("a", a, &a_counts), ("b", b, &b_counts)] {
        let mut snap = tree.snapshot();
        assert!(
            snap.nodes.iter().skip(1).all(|n| !n.edge.is_empty()),
            "tree `{name}` has an empty non-root edge: {:?}",
            snap.nodes
        );
        let restored = Tree::from_snapshot(&snap);
        let mut round_tripped = restored.snapshot();
        for node in &mut snap.nodes {
            node.tenants.sort();
        }
        for node in &mut round_tripped.nodes {
            node.tenants.sort();
        }
        assert_eq!(round_tripped, snap);
        assert_eq!(restored.get_tenant_char_count(), *counts);
        assert_eq!(restored.total_char_size(), tree.total_char_size());
    }
}

fn assert_tenant_counts_match(tree: &Tree) {
    let used = tree.get_used_size_per_tenant();
    assert_eq!(
        tree.total_char_size(),
        used.values().copied().sum::<usize>()
    );
    for (tenant, &chars) in &used {
        assert_eq!(tree.tenant_char_size(&Arc::from(tenant.as_str())), chars);
    }
    for (tenant, &chars) in &tree.get_tenant_char_count() {
        assert_eq!(used.get(tenant).copied().unwrap_or(0), chars);
    }
}

fn wait_until(cond: impl Fn() -> bool) -> bool {
    for _ in 0..10_000 {
        if cond() {
            return true;
        }
        thread::yield_now();
    }
    let (_tx, rx) = mpsc::channel::<()>();
    for _ in 0..10_000 {
        if cond() {
            return true;
        }
        let _ = rx.recv_timeout(Duration::from_millis(1));
    }
    cond()
}

#[test]
fn merge_tree_reciprocal_concurrent_merges_do_not_deadlock() {
    let timeout = Duration::from_secs(10);
    let build_pair = || {
        let a = Arc::new(Tree::new());
        let b = Arc::new(Tree::new());
        for i in 0..8 {
            let ta = format!("ta-{i}");
            let tb = format!("tb-{i}");
            a.insert_text("ab", &ta);
            a.insert_text("ax", &ta);
            b.insert_text("ab", &tb);
        }
        (a, b)
    };
    let wait_both = |rx: &mpsc::Receiver<&'static str>| {
        for _ in 0..2 {
            rx.recv_timeout(timeout)
                .expect("reciprocal merge timed out (possible deadlock)");
        }
    };

    {
        let (a, b) = build_pair();
        let b_ab = Arc::clone(b.root.children.get(&'a').unwrap().value());
        let (snap_tx, snap_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel();
        let (done1_tx, done1_rx) = mpsc::channel();
        let (done2_tx, done2_rx) = mpsc::channel();

        let h1 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                MERGE_AFTER_CLONE_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        let _ = snap_tx.send(());
                        let _ = go_rx.recv_timeout(timeout);
                    }));
                });
                a.merge_tree(&b);
                let _ = done1_tx.send("a->b");
            })
        };
        snap_rx
            .recv_timeout(timeout)
            .expect("a.merge_tree(&b) never reached post-snapshot checkpoint");

        let hold_b_ab = b_ab.text.write();
        let h2 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                b.merge_tree(&a);
                let _ = done2_tx.send("b->a");
            })
        };
        if !wait_until(|| b.root.children.try_get(&'a').is_locked()) {
            let _ = go_tx.send(());
            drop(hold_b_ab);
            panic!("b.merge_tree(&a) never parked on Case 3 split entry");
        }

        let _ = go_tx.send(());
        let res1 = done1_rx.recv_timeout(timeout);
        drop(hold_b_ab);
        res1.expect("a.merge_tree(&b) did not complete while b->a held Case 3 split entry");
        done2_rx
            .recv_timeout(timeout)
            .expect("b.merge_tree(&a) timed out after releasing split lock");
        h1.join().expect("a.merge_tree(&b) panicked");
        h2.join().expect("b.merge_tree(&a) panicked");
        assert_reciprocal_merge_result(&a, &b);
    }

    {
        let (a, b) = build_pair();
        let a_a = Arc::clone(a.root.children.get(&'a').unwrap().value());
        let a_b = Arc::clone(a_a.children.get(&'b').unwrap().value());
        let (snap_tx, snap_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel();
        let (done1_tx, done1_rx) = mpsc::channel();
        let (done2_tx, done2_rx) = mpsc::channel();

        let h2 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                MERGE_AFTER_CLONE_HOOK.with(|cell| {
                    *cell.borrow_mut() = Some(Box::new(move || {
                        let _ = snap_tx.send(());
                        let _ = go_rx.recv_timeout(timeout);
                    }));
                });
                b.merge_tree(&a);
                let _ = done2_tx.send("b->a");
            })
        };
        snap_rx
            .recv_timeout(timeout)
            .expect("b.merge_tree(&a) never reached post-snapshot checkpoint");

        let hold_a_b = a_b.text.write();
        let h1 = {
            let (a, b) = (Arc::clone(&a), Arc::clone(&b));
            thread::spawn(move || {
                a.merge_tree(&b);
                let _ = done1_tx.send("a->b");
            })
        };
        if !wait_until(|| {
            a_a.tenant_last_access_time.contains_key("tb-0")
                && a_a.children.try_get(&'b').is_locked()
        }) {
            let _ = go_tx.send(());
            drop(hold_a_b);
            panic!("a.merge_tree(&b) never parked on Case 2 remainder");
        }

        let _ = go_tx.send(());
        let res2 = done2_rx.recv_timeout(timeout);
        drop(hold_a_b);
        res2.expect("b.merge_tree(&a) did not complete Case 3 split while a->b held remainder");
        done1_rx
            .recv_timeout(timeout)
            .expect("a.merge_tree(&b) timed out after releasing remainder lock");
        h1.join().expect("a.merge_tree(&b) panicked");
        h2.join().expect("b.merge_tree(&a) panicked");
        assert_reciprocal_merge_result(&a, &b);
    }

    for _ in 0..64 {
        let (a, b) = build_pair();
        let start = Arc::new(Barrier::new(2));
        let (tx, rx) = mpsc::channel();
        let h1 = {
            let (a, b, start, tx) = (
                Arc::clone(&a),
                Arc::clone(&b),
                Arc::clone(&start),
                tx.clone(),
            );
            thread::spawn(move || {
                start.wait();
                a.merge_tree(&b);
                let _ = tx.send("a->b");
            })
        };
        let h2 = {
            let (a, b, start) = (Arc::clone(&a), Arc::clone(&b), Arc::clone(&start));
            thread::spawn(move || {
                start.wait();
                b.merge_tree(&a);
                let _ = tx.send("b->a");
            })
        };

        wait_both(&rx);
        h1.join().expect("a.merge_tree(&b) panicked");
        h2.join().expect("b.merge_tree(&a) panicked");
        assert_reciprocal_merge_result(&a, &b);
    }
}

#[test]
fn merge_tree_case2_remainder_uses_consistent_tenant_snapshot() {
    {
        let local = Tree::new();
        local.insert_text("ab", "t0");
        local.insert_text("ax", "t0");
        local.insert_text("aby", "t0");

        let remote = Tree::new();
        remote.insert_text("abc", "t1");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());

        thread::scope(|scope| {
            let held = local_b.text.write();
            scope.spawn(|| local.merge_tree(&remote));

            if !wait_until(|| local_a.tenant_last_access_time.contains_key("t1")) {
                drop(held);
                panic!("merge never reached prefix node `a`");
            }

            remote.insert_text("abc", "t2");
            drop(held);
        });

        let local_c = Arc::clone(local_b.children.get(&'c').unwrap().value());
        for (name, node) in [("a", &local_a), ("b", &local_b), ("c", &local_c)] {
            assert!(
                node.tenant_last_access_time.contains_key("t1"),
                "fragment `{name}` must contain snapped tenant t1"
            );
            assert!(
                !node.tenant_last_access_time.contains_key("t2"),
                "fragment `{name}` must not observe post-snapshot tenant t2"
            );
        }
        assert_eq!(
            local_c.last_tenant.read().as_deref().map(AsRef::as_ref),
            Some("t1")
        );
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Tree::new();
        local.insert_text("abcx", "t0");
        local.insert_text("ax", "t0");
        local.insert_text("aby", "t0");

        let remote = Tree::new();
        remote.insert_text("abcd", "t1");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());

        thread::scope(|scope| {
            let held = local_b.text.write();
            scope.spawn(|| local.merge_tree(&remote));

            if !wait_until(|| local_a.tenant_last_access_time.contains_key("t1")) {
                drop(held);
                panic!("merge never reached prefix node `a`");
            }

            remote.insert_text("abcd", "t2");
            drop(held);
        });

        let local_c = Arc::clone(local_b.children.get(&'c').unwrap().value());
        let local_d = Arc::clone(local_c.children.get(&'d').unwrap().value());
        for (name, node) in [
            ("a", &local_a),
            ("b", &local_b),
            ("c", &local_c),
            ("d", &local_d),
        ] {
            assert!(
                node.tenant_last_access_time.contains_key("t1"),
                "fragment `{name}` must contain snapped tenant t1"
            );
            assert!(
                !node.tenant_last_access_time.contains_key("t2"),
                "fragment `{name}` must not observe post-snapshot tenant t2"
            );
        }
        assert_eq!(
            local_d.last_tenant.read().as_deref().map(AsRef::as_ref),
            Some("t1")
        );
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_does_not_orphan_concurrently_inserted_descendant_tenants() {
    {
        let local = Arc::new(Tree::new());
        local.insert_text("a", "L");
        local.insert_text("x", "T");

        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let (tx, rx) = mpsc::channel();
        let held = local_a.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| local.root.children.try_get(&'a').is_locked()) {
            drop(held);
            panic!("merge never reached Case 1 lock on `a`");
        }

        remote.insert_text("ab", "T");
        drop(held);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("Case 1 merge timed out");
        handle.join().expect("Case 1 merge panicked");

        assert!(local_a.tenant_last_access_time.contains_key("R"));
        assert!(!local_a.tenant_last_access_time.contains_key("T"));
        assert!(
            local_a.children.get(&'b').is_none(),
            "child `b` for unsnapped tenant T must not be orphaned under `a`"
        );
        assert_eq!(local.prefix_match_tenant("ab", "T"), "");
        assert_eq!(local.prefix_match_tenant("x", "T"), "x");
        assert_eq!(local.tenant_char_size(&Arc::from("T")), 1 + NODE_WEIGHT);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        local.insert_text("a", "L");
        local.insert_text("x", "T");

        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");
        remote.insert_text("ab", "R");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let (tx, rx) = mpsc::channel();
        let held = local_a.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| local.root.children.try_get(&'a').is_locked()) {
            drop(held);
            panic!("merge never reached Case 1 lock on `a`");
        }

        remote.insert_text("abc", "T");
        drop(held);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("Case 1 existing-child merge timed out");
        handle.join().expect("Case 1 existing-child merge panicked");

        assert!(!local_a.tenant_last_access_time.contains_key("T"));
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
        assert!(local_b.tenant_last_access_time.contains_key("R"));
        assert!(!local_b.tenant_last_access_time.contains_key("T"));
        assert!(local_b.children.get(&'c').is_none());
        assert_eq!(local.prefix_match_tenant("ab", "R"), "ab");
        assert_eq!(local.prefix_match_tenant("abc", "T"), "");
        assert_eq!(local.tenant_char_size(&Arc::from("T")), 1 + NODE_WEIGHT);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        local.insert_text("ab", "t0");
        local.insert_text("ax", "t0");
        local.insert_text("aby", "t0");

        let remote = Arc::new(Tree::new());
        remote.insert_text("abc", "t1");

        let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
        let (tx, rx) = mpsc::channel();
        let held = local_b.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| local_a.tenant_last_access_time.contains_key("t1")) {
            drop(held);
            panic!("merge never reached Case 2 prefix node `a`");
        }

        remote.insert_text("abcd", "t2");
        drop(held);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("Case 2 child merge timed out");
        handle.join().expect("Case 2 child merge panicked");

        let local_c = Arc::clone(local_b.children.get(&'c').unwrap().value());
        assert!(local_c.tenant_last_access_time.contains_key("t1"));
        assert!(!local_c.tenant_last_access_time.contains_key("t2"));
        assert!(
            local_c.children.get(&'d').is_none(),
            "child `d` for unsnapped tenant t2 must not be orphaned under `c`"
        );
        assert_eq!(local.prefix_match_tenant("abcd", "t2"), "");
        assert_eq!(local.tenant_char_size(&Arc::from("t2")), 0);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: Vec::new(),
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "a".to_string(),
                    tenants: Vec::new(),
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "b".to_string(),
                    tenants: vec![("t1".to_string(), 5)],
                    child_count: 0,
                },
            ],
        };
        let remote = Tree::from_snapshot(&snap);

        let local_graft = Tree::new();
        local_graft.merge_tree(&remote);
        let ga = Arc::clone(local_graft.root.children.get(&'a').unwrap().value());
        let gb = Arc::clone(ga.children.get(&'b').unwrap().value());
        assert!(gb.tenant_last_access_time.contains_key("t1"));
        assert_eq!(
            local_graft.get_tenant_char_count(),
            local_graft.get_used_size_per_tenant()
        );

        let local_case1 = Tree::new();
        local_case1.insert_text("a", "t0");
        local_case1.merge_tree(&remote);
        let ca = Arc::clone(local_case1.root.children.get(&'a').unwrap().value());
        let cb = Arc::clone(ca.children.get(&'b').unwrap().value());
        assert!(cb.tenant_last_access_time.contains_key("t1"));
        assert_eq!(
            local_case1.get_tenant_char_count(),
            local_case1.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_graft_preserves_valid_last_tenant_cache() {
    {
        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: vec![("t1".to_string(), 1), ("t2".to_string(), 2)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "ab".to_string(),
                    tenants: vec![("t1".to_string(), 10), ("t2".to_string(), 20)],
                    child_count: 0,
                },
            ],
        };
        let remote = Tree::from_snapshot(&snap);
        let local = Tree::new();
        local.merge_tree(&remote);
        let grafted = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert!(grafted.last_tenant.read().is_none());
    }

    {
        let remote = Tree::new();
        remote.insert_text("ab", "t1");
        remote.insert_text("ab", "t2");
        remote.insert_text("abc", "t1");
        remote.insert_text("abc", "t2");

        let local = Tree::new();
        local.merge_tree(&remote);
        let grafted_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let grafted_c = Arc::clone(grafted_ab.children.get(&'c').unwrap().value());
        assert_eq!(
            grafted_ab.last_tenant.read().as_deref().map(AsRef::as_ref),
            Some("t1")
        );
        assert_eq!(
            grafted_c.last_tenant.read().as_deref().map(AsRef::as_ref),
            Some("t1")
        );
    }

    {
        let remote = Tree::new();
        remote.insert_text("ab", "t1");
        let remote_ab = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        *remote_ab.last_tenant.write() = Some(intern_tenant("evicted"));

        let local = Tree::new();
        local.merge_tree(&remote);
        let grafted_ab = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert!(grafted_ab.last_tenant.read().is_none());
    }
}

#[test]
fn merge_tree_pulls_up_parent_tenants_for_mid_clone_descendant_insert() {
    let local = Arc::new(Tree::new());
    local.insert_text("a", "L");
    local.insert_text("x", "T");

    let remote = Arc::new(Tree::new());
    remote.insert_text("0", "R");
    remote.insert_text("0z", "R");
    remote.insert_text("a", "R");

    let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_z = remote_z.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        panic!("clone never parked on sibling gate `z`");
    }

    remote.insert_text("ab", "T");
    drop(hold_z);
    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
    assert!(local.root.tenant_last_access_time.contains_key("T"));
    assert!(local_a.tenant_last_access_time.contains_key("T"));
    assert!(local_b.tenant_last_access_time.contains_key("T"));
    assert_eq!(local.prefix_match_tenant("ab", "T"), "ab");
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_preserves_child_tenant_on_concurrent_parent_reattach() {
    let local = Arc::new(Tree::new());
    local.insert_text("a", "T");

    let snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("R".to_string(), 1)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "0".to_string(),
                tenants: vec![("R".to_string(), 2)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "z".to_string(),
                tenants: vec![("R".to_string(), 3)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "a".to_string(),
                tenants: vec![("R".to_string(), 4)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "b".to_string(),
                tenants: vec![("R".to_string(), 5), ("T".to_string(), 6)],
                child_count: 0,
            },
        ],
    };
    let remote = Arc::new(Tree::from_snapshot(&snap));
    let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_z = remote_z.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        panic!("clone never parked on sibling gate `z`");
    }

    remote.insert_text("a", "T");
    drop(hold_z);
    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
    assert!(local_b.tenant_last_access_time.contains_key("R"));
    assert!(local_b.tenant_last_access_time.contains_key("T"));
    assert_eq!(local.prefix_match_tenant("ab", "T"), "ab");
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_preserves_descendants_when_intermediate_node_empties() {
    {
        let local = Arc::new(Tree::new());
        local.insert_text("pa", "R");

        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: vec![("R".to_string(), 1)],
                    child_count: 2,
                },
                SnapshotNode {
                    edge: "0".to_string(),
                    tenants: vec![("R".to_string(), 2)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "z".to_string(),
                    tenants: vec![("R".to_string(), 3)],
                    child_count: 0,
                },
                SnapshotNode {
                    edge: "p".to_string(),
                    tenants: vec![("R".to_string(), 4)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "a".to_string(),
                    tenants: Vec::new(),
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "b".to_string(),
                    tenants: vec![("R".to_string(), 5)],
                    child_count: 0,
                },
            ],
        };
        let remote = Arc::new(Tree::from_snapshot(&snap));
        let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_z = remote_z.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
            drop(hold_z);
            panic!("clone never parked on sibling gate `z`");
        }

        remote.insert_text("pa", "T");
        drop(hold_z);
        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        assert_eq!(local.prefix_match_tenant("pab", "R"), "pab");
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        local.insert_text("pa", "R");

        let snap = TreeSnapshot {
            nodes: vec![
                SnapshotNode {
                    edge: String::new(),
                    tenants: vec![("R".to_string(), 1)],
                    child_count: 3,
                },
                SnapshotNode {
                    edge: "0".to_string(),
                    tenants: vec![("R".to_string(), 2)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "z".to_string(),
                    tenants: vec![("R".to_string(), 3)],
                    child_count: 0,
                },
                SnapshotNode {
                    edge: "p".to_string(),
                    tenants: vec![("R".to_string(), 4)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "a".to_string(),
                    tenants: Vec::new(),
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "b".to_string(),
                    tenants: vec![("R".to_string(), 5)],
                    child_count: 0,
                },
                SnapshotNode {
                    edge: "q".to_string(),
                    tenants: vec![("R".to_string(), 6)],
                    child_count: 1,
                },
                SnapshotNode {
                    edge: "w".to_string(),
                    tenants: vec![("R".to_string(), 7)],
                    child_count: 0,
                },
            ],
        };
        let remote = Arc::new(Tree::from_snapshot(&snap));
        let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());
        let remote_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let remote_w = Arc::clone(remote_q.children.get(&'w').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_z = remote_z.text.write();
        let hold_w = remote_w.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
            drop(hold_z);
            drop(hold_w);
            panic!("clone never parked on gate `z`");
        }
        remote.insert_text("pa", "T");
        drop(hold_z);

        if !wait_until(|| remote_q.children.try_get_mut(&'w').is_locked()) {
            drop(hold_w);
            panic!("clone never parked on gate `w`");
        }
        remote.remove_tenant_all(&Arc::from("T"));
        drop(hold_w);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let local_p = Arc::clone(local.root.children.get(&'p').unwrap().value());
        let local_a = Arc::clone(local_p.children.get(&'a').unwrap().value());
        let local_b = Arc::clone(local_a.children.get(&'b').unwrap().value());
        assert!(!local_a.tenant_last_access_time.contains_key("T"));
        assert!(local_b.tenant_last_access_time.contains_key("R"));
        assert_eq!(local.prefix_match_tenant("pab", "R"), "pab");
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_drops_evicted_mid_clone_descendants_without_orphans() {
    let local = Arc::new(Tree::new());
    local.insert_text("a", "L");
    local.insert_text("x", "T");

    let snap = TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![("R".to_string(), 1)],
                child_count: 3,
            },
            SnapshotNode {
                edge: "0".to_string(),
                tenants: vec![("R".to_string(), 2)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "z".to_string(),
                tenants: vec![("R".to_string(), 3)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "a".to_string(),
                tenants: vec![("R".to_string(), 4)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "q".to_string(),
                tenants: vec![("R".to_string(), 5)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "w".to_string(),
                tenants: vec![("R".to_string(), 6)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "u".to_string(),
                tenants: vec![("R".to_string(), 7)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "v".to_string(),
                tenants: Vec::new(),
                child_count: 0,
            },
        ],
    };
    let remote = Arc::new(Tree::from_snapshot(&snap));
    let remote_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let remote_z = Arc::clone(remote_0.children.get(&'z').unwrap().value());
    let remote_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
    let remote_w = Arc::clone(remote_q.children.get(&'w').unwrap().value());
    let remote_u = Arc::clone(remote_w.children.get(&'u').unwrap().value());
    let remote_v = Arc::clone(remote_u.children.get(&'v').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_z = remote_z.text.write();
    let hold_v = remote_v.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| remote_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        drop(hold_v);
        panic!("clone never parked on gate `z`");
    }
    remote.insert_text("ab", "T");
    remote.insert_text("abc", "T");
    drop(hold_z);

    if !wait_until(|| remote_u.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v);
        panic!("clone never parked on gate `v`");
    }
    remote.evict_tenant_by_size(0);
    drop(hold_v);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let local_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    assert!(local_a.tenant_last_access_time.contains_key("L"));
    assert!(!local_a.tenant_last_access_time.contains_key("R"));
    assert!(!local_a.tenant_last_access_time.contains_key("T"));
    assert!(local_a.children.get(&'b').is_none());
    assert_eq!(local.prefix_match_tenant("abc", "T"), "");
    assert_eq!(local.prefix_match_tenant("x", "T"), "x");
    assert_eq!(local.tenant_char_size(&Arc::from("T")), 1 + NODE_WEIGHT);
    assert_tenant_counts_match(&local);

    let t: TenantId = Arc::from("T");
    let local2 = Arc::new(Tree::new());
    local2.insert_text("a", "L");
    local2.insert_text("x", "T");
    let remote2 = Arc::new(Tree::from_snapshot(&snap));
    let r2_0 = Arc::clone(remote2.root.children.get(&'0').unwrap().value());
    let r2_z = Arc::clone(r2_0.children.get(&'z').unwrap().value());
    let r2_q = Arc::clone(remote2.root.children.get(&'q').unwrap().value());
    let r2_w = Arc::clone(r2_q.children.get(&'w').unwrap().value());
    let r2_u = Arc::clone(r2_w.children.get(&'u').unwrap().value());
    let r2_v = Arc::clone(r2_u.children.get(&'v').unwrap().value());

    let (tx2, rx2) = mpsc::channel();
    let hold_z2 = r2_z.text.write();
    let hold_v2 = r2_v.text.write();
    let h2 = {
        let (local2, remote2) = (Arc::clone(&local2), Arc::clone(&remote2));
        thread::spawn(move || {
            local2.merge_tree(&remote2);
            let _ = tx2.send(());
        })
    };

    if !wait_until(|| r2_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z2);
        drop(hold_v2);
        panic!("clone never parked on gate `z`");
    }
    remote2.insert_text("ab", "T");
    remote2.insert_text("abc", "T");
    drop(hold_z2);

    if !wait_until(|| r2_u.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v2);
        panic!("clone never parked on gate `v`");
    }
    remote2.remove_tenant_all(&t);
    drop(hold_v2);

    rx2.recv_timeout(Duration::from_secs(10))
        .expect("cascade merge timed out");
    h2.join().expect("cascade merge panicked");

    let local2_a = Arc::clone(local2.root.children.get(&'a').unwrap().value());
    assert!(!local2_a.tenant_last_access_time.contains_key("T"));
    assert!(local2_a.children.get(&'b').is_none());
    assert_eq!(local2.prefix_match_tenant("abc", "T"), "");
    assert_eq!(
        local2.get_tenant_char_count(),
        local2.get_used_size_per_tenant()
    );

    let local3 = Arc::new(Tree::new());
    local3.insert_text("a", "L");
    local3.insert_text("x", "T");
    let remote3 = Arc::new(Tree::from_snapshot(&snap));
    let r3_0 = Arc::clone(remote3.root.children.get(&'0').unwrap().value());
    let r3_z = Arc::clone(r3_0.children.get(&'z').unwrap().value());
    let r3_q = Arc::clone(remote3.root.children.get(&'q').unwrap().value());
    let r3_w = Arc::clone(r3_q.children.get(&'w').unwrap().value());
    let r3_u = Arc::clone(r3_w.children.get(&'u').unwrap().value());
    let r3_v = Arc::clone(r3_u.children.get(&'v').unwrap().value());

    let (tx3, rx3) = mpsc::channel();
    let hold_z3 = r3_z.text.write();
    let hold_v3 = r3_v.text.write();
    let h3 = {
        let (local3, remote3) = (Arc::clone(&local3), Arc::clone(&remote3));
        thread::spawn(move || {
            local3.merge_tree(&remote3);
            let _ = tx3.send(());
        })
    };

    if !wait_until(|| r3_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z3);
        drop(hold_v3);
        panic!("clone never parked on gate `z`");
    }
    remote3.insert_text("ab", "T");
    drop(hold_z3);

    if !wait_until(|| r3_u.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v3);
        panic!("clone never parked on gate `v`");
    }
    remote3.clear();
    drop(hold_v3);

    rx3.recv_timeout(Duration::from_secs(10))
        .expect("clear merge timed out");
    h3.join().expect("clear merge panicked");

    let local3_a = Arc::clone(local3.root.children.get(&'a').unwrap().value());
    assert!(!local3_a.tenant_last_access_time.contains_key("T"));
    assert!(local3_a.children.get(&'b').is_none());
    assert_eq!(local3.prefix_match_tenant("ab", "T"), "");
    assert_eq!(local3.tenant_char_size(&t), 1 + NODE_WEIGHT);
    assert_eq!(
        local3.get_tenant_char_count(),
        local3.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_preserves_surviving_descendant_across_mid_clone_targeted_eviction() {
    let t: TenantId = Arc::from("T");
    let tmp: TenantId = Arc::from("tmp");

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        remote.insert_text("abc", "tmp");
        remote.insert_text("ab", "tmp");
        remote.insert_text("a", "tmp");
        remote.insert_text("abc", "T");
        remote.remove_tenant_all(&tmp);
        remote.insert_text("qwuv", "G");
        remote.insert_text("qwu", "G");
        remote.insert_text("qw", "G");
        remote.insert_text("q", "G");

        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
        let r_c = Arc::clone(r_b.children.get(&'c').unwrap().value());
        let removed_a = remote.remove_tenant_from_node(&r_a, &t);
        remote.sub_tenant_chars(&t, removed_a);
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(r_b.tenant_last_access_time.contains_key("T"));
        assert!(r_c.tenant_last_access_time.contains_key("T"));

        let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
        let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());
        let r_v = Arc::clone(r_u.children.get(&'v').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_v = r_v.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_u.children.try_get_mut(&'v').is_locked()) {
            drop(hold_v);
            panic!("clone never parked on gate `v`");
        }
        remote.evict_by_tenant(&t, 1 + NODE_WEIGHT);
        assert!(!r_c.tenant_last_access_time.contains_key("T"));
        assert!(r_b.tenant_last_access_time.contains_key("T"));
        drop(hold_v);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_b.tenant_last_access_time.contains_key("T"));
        assert!(l_b.children.get(&'c').is_none());
        assert_eq!(local.tenant_char_size(&t), 1 + NODE_WEIGHT);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        local.insert_text("ab", "T");

        let remote = Arc::new(Tree::new());
        remote.insert_text("ab", "R");
        remote.insert_text("a", "R");
        remote.insert_text("abx", "T");
        remote.insert_text("abc", "T");
        remote.insert_text("qwuv", "G");
        remote.insert_text("qwu", "G");
        remote.insert_text("qw", "G");
        remote.insert_text("q", "G");

        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let removed_a = remote.remove_tenant_from_node(&r_a, &t);
        remote.sub_tenant_chars(&t, removed_a);
        let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
        let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());
        let r_v = Arc::clone(r_u.children.get(&'v').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_v = r_v.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_u.children.try_get_mut(&'v').is_locked()) {
            drop(hold_v);
            panic!("clone never parked on gate `v`");
        }
        remote.evict_by_tenant(&t, 2 * (1 + NODE_WEIGHT));
        drop(hold_v);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        assert_eq!(local.prefix_match_tenant("abc", "T"), "abc");
        assert_eq!(local.prefix_match_tenant("abx", "T"), "ab");
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_keeps_child_tenant_across_static_gap_above_live_parent() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    let remote = Arc::new(Tree::new());
    remote.insert_text("0yz", "R");
    remote.insert_text("0y", "R");
    remote.insert_text("0", "R");
    remote.insert_text("xab", "R");
    remote.insert_text("xa", "R");
    remote.insert_text("x", "R");
    remote.insert_text("xab", "T");

    let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let r_y = Arc::clone(r_0.children.get(&'y').unwrap().value());
    let r_z = Arc::clone(r_y.children.get(&'z').unwrap().value());
    let r_x = Arc::clone(remote.root.children.get(&'x').unwrap().value());
    let r_a = Arc::clone(r_x.children.get(&'a').unwrap().value());
    let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
    let removed_x = remote.remove_tenant_from_node(&r_x, &t);
    let removed_a = remote.remove_tenant_from_node(&r_a, &t);
    remote.sub_tenant_chars(&t, removed_x + removed_a);
    assert!(!r_x.tenant_last_access_time.contains_key("T"));
    assert!(!r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));

    let (tx, rx) = mpsc::channel();
    let hold_z = r_z.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| r_y.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        panic!("clone never parked on gate `z`");
    }
    remote.insert_text("xab", "T");
    let removed_x = remote.remove_tenant_from_node(&r_x, &t);
    remote.sub_tenant_chars(&t, removed_x);
    assert!(!r_x.tenant_last_access_time.contains_key("T"));
    assert!(r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));
    drop(hold_z);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let l_x = Arc::clone(local.root.children.get(&'x').unwrap().value());
    let l_a = Arc::clone(l_x.children.get(&'a').unwrap().value());
    let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
    assert!(!l_x.tenant_last_access_time.contains_key("T"));
    assert!(l_a.tenant_last_access_time.contains_key("T"));
    assert!(l_b.tenant_last_access_time.contains_key("T"));
    assert_eq!(local.tenant_char_size(&t), 2 * (1 + NODE_WEIGHT));
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_does_not_fabricate_purged_suffix_on_parent_reinsert() {
    let t: TenantId = Arc::from("T");

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let removed_a = remote.remove_tenant_from_node(&r_a, &t);
        remote.sub_tenant_chars(&t, removed_a);
        remote.insert_text("qwu", "G");
        remote.insert_text("qw", "G");
        remote.insert_text("q", "G");

        let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
        let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_u = r_u.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_w.children.try_get_mut(&'u').is_locked()) {
            drop(hold_u);
            panic!("clone never parked on gate `u`");
        }
        remote.remove_tenant_all(&t);
        remote.insert_text("a", "T");
        drop(hold_u);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert_eq!(local.prefix_match_tenant("ab", "T"), "a");
        assert!(l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_a.children.get(&'b').is_none());
        assert_eq!(local.tenant_char_size(&t), 1 + NODE_WEIGHT);
        let used = local.get_used_size_per_tenant();
        assert_eq!(used.get("T").copied().unwrap_or(0), 1 + NODE_WEIGHT);
        assert_eq!(
            local.total_char_size(),
            used.values().copied().sum::<usize>()
        );
        for (tenant, &chars) in &used {
            assert_eq!(local.tenant_char_size(&Arc::from(tenant.as_str())), chars);
        }
        for (tenant, &chars) in &local.get_tenant_char_count() {
            assert_eq!(used.get(tenant).copied().unwrap_or(0), chars);
        }
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        remote.insert_text("ab", "R");
        remote.insert_text("a", "R");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let removed_a = remote.remove_tenant_from_node(&r_a, &t);
        remote.sub_tenant_chars(&t, removed_a);
        remote.insert_text("qwu", "G");
        remote.insert_text("qw", "G");
        remote.insert_text("q", "G");

        let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
        let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
        let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_u = r_u.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_w.children.try_get_mut(&'u').is_locked()) {
            drop(hold_u);
            panic!("clone never parked on gate `u`");
        }
        remote.remove_tenant_all(&t);
        remote.insert_text("a", "T");
        drop(hold_u);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert_eq!(local.prefix_match_tenant("ab", "T"), "a");
        assert!(l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_b.tenant_last_access_time.contains_key("R"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 1 + NODE_WEIGHT);
        let used = local.get_used_size_per_tenant();
        assert_eq!(used.get("T").copied().unwrap_or(0), 1 + NODE_WEIGHT);
        assert_eq!(
            local.total_char_size(),
            used.values().copied().sum::<usize>()
        );
        for (tenant, &chars) in &used {
            assert_eq!(local.tenant_char_size(&Arc::from(tenant.as_str())), chars);
        }
        for (tenant, &chars) in &local.get_tenant_char_count() {
            assert_eq!(used.get(tenant).copied().unwrap_or(0), chars);
        }
    }
}

#[test]
fn merge_tree_drops_mid_clone_insert_when_purge_strips_ancestors_first() {
    let t: TenantId = Arc::from("T");
    let build_remote = || {
        let remote = Arc::new(Tree::new());
        remote.insert_text("0z", "R");
        remote.insert_text("0", "R");
        remote.insert_text("a", "R");
        remote
    };

    for insert_three_levels in [false, true] {
        let local = Arc::new(Tree::new());
        local.insert_text("a", "L");
        local.insert_text("x", "T");

        let remote = build_remote();
        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_z = Arc::clone(r_0.children.get(&'z').unwrap().value());
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_z = r_z.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_0.children.try_get_mut(&'z').is_locked()) {
            drop(hold_z);
            panic!("clone never parked on gate `z`");
        }
        remote.insert_text("ab", "T");
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
        let leaf = if insert_three_levels {
            remote.insert_text("abc", "T");
            Arc::clone(r_b.children.get(&'c').unwrap().value())
        } else {
            Arc::clone(&r_b)
        };

        let (purge_tx, purge_rx) = mpsc::channel();
        let hold_leaf = leaf
            .tenant_last_access_time
            .get("T")
            .expect("leaf must hold T");
        let purge_handle = {
            let (remote, t) = (Arc::clone(&remote), Arc::clone(&t));
            thread::spawn(move || {
                remote.remove_tenant_all(&t);
                let _ = purge_tx.send(());
            })
        };

        if !wait_until(|| {
            !remote.root.tenant_last_access_time.contains_key("T")
                && !r_a.tenant_last_access_time.contains_key("T")
                && (!insert_three_levels || !r_b.tenant_last_access_time.contains_key("T"))
                && leaf.text.try_write().is_none()
        }) {
            drop(hold_z);
            drop(hold_leaf);
            panic!("remove_tenant_all never stripped ancestors before pausing on leaf");
        }
        assert!(leaf.tenant_last_access_time.contains_key("T"));
        drop(hold_z);

        if !wait_until(|| remote.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0) {
            drop(hold_leaf);
            panic!("clone never waited on active purge");
        }
        drop(hold_leaf);

        purge_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("remove_tenant_all timed out");
        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        purge_handle.join().expect("remove_tenant_all panicked");
        handle.join().expect("merge panicked");

        let query = if insert_three_levels { "abc" } else { "ab" };
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_a.children.get(&'b').is_none());
        assert_eq!(local.prefix_match_tenant(query, "T"), "");
        assert!(!local
            .match_prefix_with_counts(query)
            .matched_tenants
            .iter()
            .any(|id| id.as_ref() == "T"));
        assert_eq!(local.tenant_char_size(&t), 1 + NODE_WEIGHT);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_cascades_mid_clone_drop_across_untagged_intermediate() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    let remote = Arc::new(Tree::new());
    for text in ["01234", "0123", "012", "01", "0", "xab", "xa", "x"] {
        remote.insert_text(text, "R");
    }

    let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
    let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());
    let r_3 = Arc::clone(r_2.children.get(&'3').unwrap().value());
    let r_4 = Arc::clone(r_3.children.get(&'4').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_1 = r_1.text.write();
    let hold_3 = r_3.text.write();
    let hold_4 = r_4.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| r_0.children.try_get_mut(&'1').is_locked()) {
        drop(hold_1);
        drop(hold_3);
        drop(hold_4);
        panic!("clone never parked on gate `1`");
    }
    remote.insert_text("xa", "T");
    drop(hold_1);

    if !wait_until(|| r_2.children.try_get_mut(&'3').is_locked()) {
        drop(hold_3);
        drop(hold_4);
        panic!("clone never parked on gate `3`");
    }
    remote.insert_text("xabc", "T");
    drop(hold_3);

    if !wait_until(|| r_3.children.try_get_mut(&'4').is_locked()) {
        drop(hold_4);
        panic!("clone never parked on gate `4`");
    }
    remote.remove_tenant_all(&t);
    drop(hold_4);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let l_x = Arc::clone(local.root.children.get(&'x').unwrap().value());
    let l_a = Arc::clone(l_x.children.get(&'a').unwrap().value());
    let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
    assert!(!l_x.tenant_last_access_time.contains_key("T"));
    assert!(!l_a.tenant_last_access_time.contains_key("T"));
    assert!(!l_b.tenant_last_access_time.contains_key("T"));
    assert!(l_b.children.get(&'c').is_none());
    assert_eq!(local.prefix_match_tenant("xabc", "T"), "");
    assert_eq!(local.tenant_char_size(&t), 0);
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_backfills_ancestors_across_mid_clone_edge_split() {
    let t: TenantId = Arc::from("T");

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["012", "01", "0", "pab", "p"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("pax", "S");
        remote.insert_text("pabd", "T");
        drop(hold_2);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        assert_eq!(remote.prefix_match_tenant("pabd", "T"), "pabd");
        assert_eq!(local.prefix_match_tenant("pabd", "T"), "pabd");
        let l_p = Arc::clone(local.root.children.get(&'p').unwrap().value());
        let l_a = Arc::clone(l_p.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        let l_d = Arc::clone(l_b.children.get(&'d').unwrap().value());
        assert!(l_p.tenant_last_access_time.contains_key("T"));
        assert!(l_a.tenant_last_access_time.contains_key("T"));
        assert!(l_b.tenant_last_access_time.contains_key("T"));
        assert!(l_d.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 4 + 4 * NODE_WEIGHT);
        assert_eq!(local.tenant_char_size(&t), remote.tenant_char_size(&t));
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["012", "01", "0", "pabcd", "p"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("paby", "S");
        remote.insert_text("pax", "S");
        remote.insert_text("pabcde", "T");
        drop(hold_2);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        assert_eq!(remote.prefix_match_tenant("pabcde", "T"), "pabcde");
        assert_eq!(local.prefix_match_tenant("pabcde", "T"), "pabcde");
        assert_eq!(local.tenant_char_size(&t), 6 + 5 * NODE_WEIGHT);
        assert_eq!(local.tenant_char_size(&t), remote.tenant_char_size(&t));
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["0123", "012", "01", "0", "pab", "p"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());
        let r_3 = Arc::clone(r_2.children.get(&'3').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let hold_3 = r_3.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            drop(hold_3);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("pabd", "T");
        drop(hold_2);

        if !wait_until(|| r_2.children.try_get_mut(&'3').is_locked()) {
            drop(hold_3);
            panic!("clone never parked on gate `3`");
        }
        remote.remove_tenant_all(&t);
        drop(hold_3);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_p = Arc::clone(local.root.children.get(&'p').unwrap().value());
        let l_ab = Arc::clone(l_p.children.get(&'a').unwrap().value());
        assert!(!l_p.tenant_last_access_time.contains_key("T"));
        assert!(!l_ab.tenant_last_access_time.contains_key("T"));
        assert!(l_ab.children.get(&'d').is_none());
        assert_eq!(local.prefix_match_tenant("pabd", "T"), "");
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }

    {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["0123", "012", "01", "0", "pab", "p"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());
        let r_3 = Arc::clone(r_2.children.get(&'3').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let hold_3 = r_3.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            drop(hold_3);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("pax", "S");
        remote.insert_text("pabd", "T");
        drop(hold_2);

        if !wait_until(|| r_2.children.try_get_mut(&'3').is_locked()) {
            drop(hold_3);
            panic!("clone never parked on gate `3`");
        }
        remote.remove_tenant_all(&t);
        drop(hold_3);

        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        handle.join().expect("merge panicked");

        let l_p = Arc::clone(local.root.children.get(&'p').unwrap().value());
        let l_a = Arc::clone(l_p.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_p.tenant_last_access_time.contains_key("T"));
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert!(l_b.children.get(&'d').is_none());
        assert_eq!(local.prefix_match_tenant("pabd", "T"), "");
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_drops_depth3_mid_clone_insert_when_purge_strips_root_and_ancestor() {
    let t: TenantId = Arc::from("T");

    for four_levels in [false, true] {
        let local = Arc::new(Tree::new());
        let remote = Arc::new(Tree::new());
        for text in ["01234", "0123", "012", "01", "0", "ab", "a"] {
            remote.insert_text(text, "R");
        }

        let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
        let r_1 = Arc::clone(r_0.children.get(&'1').unwrap().value());
        let r_2 = Arc::clone(r_1.children.get(&'2').unwrap().value());
        let r_3 = Arc::clone(r_2.children.get(&'3').unwrap().value());
        let r_4 = Arc::clone(r_3.children.get(&'4').unwrap().value());
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        let (tx, rx) = mpsc::channel();
        let hold_2 = r_2.text.write();
        let hold_4 = r_4.text.write();
        let handle = {
            let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
            thread::spawn(move || {
                local.merge_tree(&remote);
                let _ = tx.send(());
            })
        };

        if !wait_until(|| r_1.children.try_get_mut(&'2').is_locked()) {
            drop(hold_2);
            drop(hold_4);
            panic!("clone never parked on gate `2`");
        }
        remote.insert_text("abc", "T");
        let r_c = Arc::clone(r_b.children.get(&'c').unwrap().value());
        let leaf = if four_levels {
            remote.insert_text("abcd", "T");
            Arc::clone(r_c.children.get(&'d').unwrap().value())
        } else {
            Arc::clone(&r_c)
        };
        drop(hold_2);

        if !wait_until(|| r_3.children.try_get_mut(&'4').is_locked()) {
            drop(hold_4);
            panic!("clone never parked on gate `4`");
        }
        let (purge_tx, purge_rx) = mpsc::channel();
        let hold_leaf = leaf
            .tenant_last_access_time
            .get("T")
            .expect("leaf must hold T");
        let purge_handle = {
            let (remote, t) = (Arc::clone(&remote), Arc::clone(&t));
            thread::spawn(move || {
                remote.remove_tenant_all(&t);
                let _ = purge_tx.send(());
            })
        };
        if !wait_until(|| {
            !remote.root.tenant_last_access_time.contains_key("T")
                && !r_a.tenant_last_access_time.contains_key("T")
                && !r_b.tenant_last_access_time.contains_key("T")
                && (!four_levels || !r_c.tenant_last_access_time.contains_key("T"))
                && leaf.text.try_write().is_none()
        }) {
            drop(hold_4);
            drop(hold_leaf);
            panic!("remove_tenant_all never stripped root and ancestors before pausing on leaf");
        }
        assert!(leaf.tenant_last_access_time.contains_key("T"));
        drop(hold_4);
        if !wait_until(|| {
            !r_3.children.try_get_mut(&'4').is_locked()
                && remote.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0
        }) {
            drop(hold_leaf);
            panic!("clone never waited on active purge");
        }
        drop(hold_leaf);

        purge_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("remove_tenant_all timed out");
        rx.recv_timeout(Duration::from_secs(10))
            .expect("merge timed out");
        purge_handle.join().expect("remove_tenant_all panicked");
        handle.join().expect("merge panicked");

        let query = if four_levels { "abcd" } else { "abc" };
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!local.root.tenant_last_access_time.contains_key("T"));
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert!(l_b.children.get(&'c').is_none());
        assert_eq!(local.prefix_match_tenant(query, "T"), "");
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_eq!(
            local.get_tenant_char_count(),
            local.get_used_size_per_tenant()
        );
    }
}

#[test]
fn merge_tree_mid_clone_purge_and_sibling_reinsert_does_not_leak_purged_sibling() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    let remote = Arc::new(Tree::new());
    for text in ["ab", "a"] {
        remote.insert_text(text, "R");
    }
    remote.insert_text("ab", "T");
    remote.insert_text("ac", "T");
    let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
    let removed_a = remote.remove_tenant_from_node(&r_a, &t);
    remote.sub_tenant_chars(&t, removed_a);
    for text in ["qwu", "qw", "q"] {
        remote.insert_text(text, "G");
    }

    let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
    let r_c = Arc::clone(r_a.children.get(&'c').unwrap().value());
    assert!(!r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));
    assert!(r_c.tenant_last_access_time.contains_key("T"));

    let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
    let r_w = Arc::clone(r_q.children.get(&'w').unwrap().value());
    let r_u = Arc::clone(r_w.children.get(&'u').unwrap().value());

    let (tx, rx) = mpsc::channel();
    let hold_u = r_u.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| r_w.children.try_get_mut(&'u').is_locked()) {
        drop(hold_u);
        panic!("clone never parked on gate `u`");
    }
    remote.remove_tenant_all(&t);
    remote.insert_text("ab", "T");
    drop(hold_u);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    assert_eq!(local.prefix_match_tenant("ab", "T"), "ab");
    assert_eq!(local.prefix_match_tenant("ac", "T"), "a");
    assert!(l_a.children.get(&'c').is_none());
    assert_eq!(local.tenant_char_size(&t), 2 + 2 * NODE_WEIGHT);
    assert_eq!(local.tenant_char_size(&t), remote.tenant_char_size(&t));
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_mid_clone_temporary_parent_reattach_preserves_child_tenant() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    local.insert_text("a", "T");

    let remote = Arc::new(Tree::new());
    for text in ["0z", "0", "a", "qv", "q"] {
        remote.insert_text(text, "R");
    }
    remote.insert_text("ab", "T");
    let r_0 = Arc::clone(remote.root.children.get(&'0').unwrap().value());
    let r_z = Arc::clone(r_0.children.get(&'z').unwrap().value());
    let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
    let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());
    let r_q = Arc::clone(remote.root.children.get(&'q').unwrap().value());
    let r_v = Arc::clone(r_q.children.get(&'v').unwrap().value());
    let removed_a = remote.remove_tenant_from_node(&r_a, &t);
    remote.sub_tenant_chars(&t, removed_a);
    assert!(!r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));

    let (tx, rx) = mpsc::channel();
    let hold_z = r_z.text.write();
    let hold_v = r_v.text.write();
    let handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = tx.send(());
        })
    };

    if !wait_until(|| r_0.children.try_get_mut(&'z').is_locked()) {
        drop(hold_z);
        drop(hold_v);
        panic!("clone never parked on gate `z`");
    }
    remote.insert_text("ax", "T");
    let r_x = Arc::clone(r_a.children.get(&'x').unwrap().value());
    assert!(r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));
    assert!(r_x.tenant_last_access_time.contains_key("T"));
    drop(hold_z);

    if !wait_until(|| r_q.children.try_get_mut(&'v').is_locked()) {
        drop(hold_v);
        panic!("clone never parked on gate `v`");
    }
    let removed_a = remote.remove_tenant_from_node(&r_a, &t);
    remote.sub_tenant_chars(&t, removed_a);
    remote.insert_text("q", "R");
    assert!(!r_a.tenant_last_access_time.contains_key("T"));
    assert!(r_b.tenant_last_access_time.contains_key("T"));
    assert!(r_x.tenant_last_access_time.contains_key("T"));
    drop(hold_v);

    rx.recv_timeout(Duration::from_secs(10))
        .expect("merge timed out");
    handle.join().expect("merge panicked");

    assert_eq!(local.prefix_match_tenant("ab", "T"), "ab");
    assert_eq!(local.prefix_match_tenant("ax", "T"), "ax");
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_waits_for_in_flight_remove_tenant_all_without_orphans() {
    let t: TenantId = Arc::from("T");
    let local = Arc::new(Tree::new());
    let remote = Arc::new(Tree::new());
    remote.insert_text("a", "R");
    remote.insert_text("ab", "T");

    let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
    let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

    let (purge_tx, purge_rx) = mpsc::channel();
    let (merge_tx, merge_rx) = mpsc::channel();
    let hold_b = r_b.tenant_last_access_time.get("T").expect("b must hold T");
    let purge_handle = {
        let (remote, t) = (Arc::clone(&remote), Arc::clone(&t));
        thread::spawn(move || {
            remote.remove_tenant_all(&t);
            let _ = purge_tx.send(());
        })
    };

    if !wait_until(|| {
        !remote.root.tenant_last_access_time.contains_key("T")
            && !r_a.tenant_last_access_time.contains_key("T")
            && r_b.text.try_write().is_none()
    }) {
        drop(hold_b);
        panic!("remove_tenant_all never stripped root and `a` before pausing on `b`");
    }
    assert!(r_b.tenant_last_access_time.contains_key("T"));

    let merge_handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            local.merge_tree(&remote);
            let _ = merge_tx.send(());
        })
    };

    // Wait until the cloner has escalated to quiesce fallback while the purge is paused.
    if !wait_until(|| remote.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0) {
        drop(hold_b);
        panic!("merge_tree never waited on paused remove_tenant_all");
    }
    drop(hold_b);

    purge_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("remove_tenant_all timed out");
    merge_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("merge_tree timed out");
    purge_handle.join().expect("remove_tenant_all panicked");
    merge_handle.join().expect("merge_tree panicked");

    let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    assert!(!local.root.tenant_last_access_time.contains_key("T"));
    assert!(!l_a.tenant_last_access_time.contains_key("T"));
    assert!(l_a.children.get(&'b').is_none());
    assert_eq!(local.prefix_match_tenant("ab", "T"), "");
    assert_eq!(local.tenant_char_size(&t), 0);
    assert_eq!(remote.quiesce.quiesce_waiters.load(Ordering::Acquire), 0);
    assert_eq!(
        local.get_tenant_char_count(),
        local.get_used_size_per_tenant()
    );
}

#[test]
fn merge_tree_completes_under_continuous_remote_writers_via_quiesce() {
    let remote = Arc::new(Tree::new());
    for i in 0..64usize {
        remote.insert_text(&format!("seed/{i:02}/alpha/beta"), "seed");
    }

    let stop = Arc::new(AtomicBool::new(false));
    let (writer_done_tx, writer_done_rx) = mpsc::channel();
    let mut writers = Vec::new();
    for worker in 0..4usize {
        let remote = Arc::clone(&remote);
        let stop = Arc::clone(&stop);
        let writer_done_tx = writer_done_tx.clone();
        writers.push(thread::spawn(move || {
            let tenant = format!("w{worker}");
            let tenant_id: TenantId = Arc::from(tenant.as_str());
            let mut step = 0usize;
            while !stop.load(Ordering::Acquire) {
                let key = format!("k{worker}/{:02}/msg/{}", step % 32, step % 7);
                if step.is_multiple_of(2) {
                    remote.insert_text(&key, &tenant);
                } else {
                    let _ = remote.match_and_insert(&key, &tenant);
                }
                if step % 16 == 15 {
                    remote.evict_by_tenant(&tenant_id, 4 * NODE_WEIGHT);
                }
                if step % 64 == 63 {
                    remote.remove_tenant_all(&tenant_id);
                }
                step = step.wrapping_add(1);
            }
            let _ = writer_done_tx.send(worker);
        }));
    }
    drop(writer_done_tx);

    assert!(
        wait_until(|| remote.quiesce.mutations_started.load(Ordering::Acquire) >= 128),
        "writers never reached active contention"
    );

    let local = Arc::new(Tree::new());
    let (done_tx, done_rx) = mpsc::channel();
    let merge_handle = {
        let (local, remote) = (Arc::clone(&local), Arc::clone(&remote));
        thread::spawn(move || {
            for _ in 0..8 {
                local.merge_tree(&remote);
            }
            let _ = done_tx.send(());
        })
    };

    let merged = done_rx.recv_timeout(Duration::from_secs(10));
    merged.expect("merge_tree starved under continuous writers");
    stop.store(true, Ordering::Release);
    for _ in 0..writers.len() {
        writer_done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("writer stalled after merge_tree completed");
    }
    for handle in writers {
        handle.join().expect("writer thread panicked");
    }
    merge_handle.join().expect("merge_tree thread panicked");

    assert_eq!(remote.quiesce.quiesce_waiters.load(Ordering::Acquire), 0);
    remote.insert_text("post_quiesce_probe", "post");
    assert_eq!(
        remote.prefix_match_tenant("post_quiesce_probe", "post"),
        "post_quiesce_probe"
    );
    assert_tenant_counts_match(&local);
    assert_tenant_counts_match(&remote);

    let mut stack = vec![Arc::clone(&local.root)];
    while let Some(node) = stack.pop() {
        if let Some(ref last) = *node.last_tenant.read() {
            assert!(
                node.tenant_last_access_time.contains_key(last),
                "stale last_tenant `{last}` on merged node"
            );
        }
        for child in &node.children {
            stack.push(Arc::clone(child.value()));
        }
    }
}

#[test]
fn merge_tree_self_merge_is_immediate_noop() {
    let tree = Tree::new();
    tree.insert_text("ab", "t1");
    tree.insert_text("ac", "t2");

    let started_before = tree.quiesce.mutations_started.load(Ordering::Relaxed);
    let merge_epoch_before = tree.merge_epoch.load(Ordering::Relaxed);
    let snap_before = tree.snapshot();
    let counts_before = tree.get_tenant_char_count();

    tree.merge_tree(&tree);

    assert_eq!(
        tree.quiesce.mutations_started.load(Ordering::Relaxed),
        started_before
    );
    assert_eq!(tree.merge_epoch.load(Ordering::Relaxed), merge_epoch_before);
    assert_eq!(tree.snapshot(), snap_before);
    assert_eq!(tree.get_tenant_char_count(), counts_before);
}

#[test]
fn merge_tree_concurrent_lookup_after_eviction_does_not_recreate_membership() {
    let t: TenantId = Arc::from("T");

    {
        let remote = Tree::new();
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        let (resolved, slow) = remote.resolve_tenant_readonly(&r_b);
        assert_eq!(resolved.as_ref(), "T");
        let ts_before = *r_b.tenant_last_access_time.get("T").unwrap();
        let mut updated = false;
        for _ in 0..1_024 {
            let _ = remote.finish_match(&r_b, TenantKey::clone(&resolved), slow, 2, 2);
            if *r_b.tenant_last_access_time.get("T").unwrap() > ts_before {
                updated = true;
                break;
            }
        }
        assert!(updated, "live finish_match must advance timestamp");

        remote.evict_by_tenant(&t, 0);
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(!r_b.tenant_last_access_time.contains_key("T"));

        for _ in 0..256 {
            let _ = remote.finish_match(&r_b, TenantKey::clone(&resolved), slow, 2, 2);
        }
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(
            !r_b.tenant_last_access_time.contains_key("T"),
            "finish_match must not recreate evicted membership on `b`"
        );

        let local = Tree::new();
        local.merge_tree(&remote);
        assert!(local.root.children.get(&'a').is_none());
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_eq!(local.prefix_match_tenant("ab", "T"), "");
        assert_tenant_counts_match(&remote);
        assert_tenant_counts_match(&local);
    }

    {
        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        let ts_before = *r_b.tenant_last_access_time.get("T").unwrap();
        assert_eq!(remote.prefix_match_tenant("ab", "T"), "ab");
        assert!(*r_b.tenant_last_access_time.get("T").unwrap() > ts_before);

        {
            let remote = Arc::clone(&remote);
            let t = Arc::clone(&t);
            BEFORE_LOOKUP_TOUCH_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || remote.evict_by_tenant(&t, 0)));
            });
        }
        assert_eq!(remote.prefix_match_tenant("ab", "T"), "ab");
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(
            !r_b.tenant_last_access_time.contains_key("T"),
            "prefix_match_tenant must not recreate evicted membership on `b`"
        );

        let local = Tree::new();
        local.merge_tree(&remote);
        assert!(local.root.children.get(&'a').is_none());
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_tenant_counts_match(&remote);
        assert_tenant_counts_match(&local);
    }

    {
        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");
        remote.insert_text("ab", "R");
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        {
            let remote = Arc::clone(&remote);
            let t = Arc::clone(&t);
            BEFORE_LOOKUP_TOUCH_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || remote.remove_tenant_all(&t)));
            });
        }
        assert_eq!(remote.prefix_match_tenant("ab", "T"), "ab");
        assert!(!remote.root.tenant_last_access_time.contains_key("T"));
        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(
            !r_b.tenant_last_access_time.contains_key("T"),
            "prefix_match_tenant must not recreate purged membership on `b`"
        );

        let local = Tree::new();
        local.merge_tree(&remote);
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_tenant_counts_match(&remote);
        assert_tenant_counts_match(&local);
    }

    for _ in 0..64 {
        let remote = Arc::new(Tree::new());
        remote.insert_text("a", "R");
        remote.insert_text("ab", "R");
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        let r_a = Arc::clone(remote.root.children.get(&'a').unwrap().value());
        let r_b = Arc::clone(r_a.children.get(&'b').unwrap().value());

        let start = Arc::new(Barrier::new(2));
        let stop = Arc::new(AtomicBool::new(false));
        let reader = {
            let (remote, start, stop) =
                (Arc::clone(&remote), Arc::clone(&start), Arc::clone(&stop));
            thread::spawn(move || {
                start.wait();
                while !stop.load(Ordering::Acquire) {
                    let _ = remote.prefix_match_tenant("ab", "T");
                    let _ = remote.match_prefix_with_counts("ab");
                }
            })
        };

        start.wait();
        remote.evict_by_tenant(&t, 0);
        stop.store(true, Ordering::Release);
        reader.join().expect("reader thread panicked");

        assert!(!r_a.tenant_last_access_time.contains_key("T"));
        assert!(
            !r_b.tenant_last_access_time.contains_key("T"),
            "concurrent lookup must not recreate evicted membership on `b`"
        );
        let local = Tree::new();
        local.merge_tree(&remote);
        let l_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
        let l_b = Arc::clone(l_a.children.get(&'b').unwrap().value());
        assert!(!l_a.tenant_last_access_time.contains_key("T"));
        assert!(!l_b.tenant_last_access_time.contains_key("T"));
        assert_eq!(local.tenant_char_size(&t), 0);
        assert_tenant_counts_match(&remote);
        assert_tenant_counts_match(&local);
    }
}

#[path = "internal_invariants.rs"]
mod internal_invariants;

#[test]
fn test_evict_by_tenant_detaches_empty_nodes_and_radix_prefix_match_returns_none() {
    let tree = Tree::new();
    let t1: TenantId = Arc::from("t1");
    let hash = 0x1234_5678_9abc_def0;
    tree.insert_text_with_hash("hello world", "t1", hash);
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello world").as_deref(),
        Some("t1")
    );
    assert_eq!(tree.hashed_paths(), 1);

    let full_size = "hello world".chars().count() + NODE_WEIGHT;
    tree.evict_by_tenant(&t1, full_size);
    tree.evict_by_tenant(&t1, full_size + 10);
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&full_size));
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello world").as_deref(),
        Some("t1")
    );

    <Tree as RadixTree>::evict(&tree, &t1, 0);
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello world"),
        None
    );
    assert!(tree.root.children.is_empty());
    assert_eq!(tree.hashed_paths(), 0);
    assert!(tree.entry_by_hash(hash).is_none());
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&0));
    assert_eq!(tree.total_char_size(), 0);
    assert!(tree.root.tenant_last_access_time.contains_key("t1"));

    tree.insert_text("a", "t1");
    tree.insert_text("ab", "t1");
    tree.insert_text("abc", "t1");
    let unit = 1 + NODE_WEIGHT;
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&(3 * unit)));

    tree.evict_by_tenant(&t1, 2 * unit);
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&(2 * unit)));
    assert_eq!(tree.total_char_size(), 2 * unit);
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "abc").as_deref(),
        Some("t1")
    );
    assert_eq!(tree.match_prefix_with_counts("abc").matched_char_count, 2);
    assert_eq!(tree.prefix_match_tenant("abc", "t1"), "ab");

    <Tree as RadixTree>::evict(&tree, &t1, 0);
    assert!(tree.root.children.is_empty());
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "a"), None);
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "abc"), None);
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&0));
    assert_eq!(tree.total_char_size(), 0);
    assert!(tree.root.tenant_last_access_time.contains_key("t1"));
}

#[test]
fn test_evict_by_tenant_leaf_first_branching_and_parent_promotion_order() {
    let tree = Tree::new();
    let t1: TenantId = Arc::from("t1");
    tree.insert_text("ab", "t1");
    tree.insert_text("abc", "t1");
    tree.insert_text("abe", "t1");
    let size_ab = 2 + NODE_WEIGHT;
    let size_leaf = 1 + NODE_WEIGHT;

    tree.evict_by_tenant(&t1, size_ab + size_leaf);
    assert_eq!(
        tree.get_tenant_char_count().get("t1"),
        Some(&(size_ab + size_leaf))
    );
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "abc").as_deref(),
        Some("t1")
    );
    assert_eq!(tree.match_prefix_with_counts("abc").matched_char_count, 2);
    assert_eq!(tree.match_prefix_with_counts("abe").matched_char_count, 3);
    assert_eq!(tree.prefix_match_tenant("abe", "t1"), "abe");

    tree.insert_text("abx", "t1");
    tree.evict_by_tenant(&t1, size_ab);
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&size_ab));
    assert_eq!(tree.total_char_size(), size_ab);
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "abx").as_deref(),
        Some("t1")
    );
    assert_eq!(tree.match_prefix_with_counts("abx").matched_char_count, 2);
    assert_eq!(tree.prefix_match_tenant("abx", "t1"), "ab");
    assert!(tree.root.children.get(&'a').unwrap().children.is_empty());

    let promo = Tree::new();
    promo.insert_text("p", "t1");
    promo.insert_text("pq", "t1");
    promo.insert_text("r", "t1");
    promo.insert_text("s", "t1");
    let unit = 1 + NODE_WEIGHT;

    promo.evict_by_tenant(&t1, 2 * unit);
    assert_eq!(promo.get_tenant_char_count().get("t1"), Some(&(2 * unit)));
    assert_eq!(<Tree as RadixTree>::prefix_match(&promo, "pq"), None);
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&promo, "r").as_deref(),
        Some("t1")
    );
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&promo, "s").as_deref(),
        Some("t1")
    );
    assert!(promo.root.tenant_last_access_time.contains_key("t1"));
}

#[test]
fn test_evict_by_tenant_shared_prefix_preserves_other_tenant_and_detaches_sole_leaf() {
    let tree = Tree::new();
    let t1: TenantId = Arc::from("t1");
    let t2: TenantId = Arc::from("t2");

    tree.insert_text("hello ", "t1");
    tree.insert_text("hello world", "t1");
    tree.insert_text("hello world!", "t1");
    tree.insert_text("hello ", "t2");
    tree.insert_text("hello world", "t2");
    tree.insert_text("hello there", "t2");

    let size_hello = "hello ".len() + NODE_WEIGHT;
    let size_world = "world".len() + NODE_WEIGHT;
    let size_there = "there".len() + NODE_WEIGHT;
    let size_bang = 1 + NODE_WEIGHT;
    let t2_expected = size_hello + size_world + size_there;

    assert_eq!(
        tree.get_tenant_char_count().get("t1"),
        Some(&(size_hello + size_world + size_bang))
    );
    assert_eq!(tree.get_tenant_char_count().get("t2"), Some(&t2_expected));

    tree.evict_by_tenant(&t1, size_hello + size_world);
    assert_eq!(
        tree.get_tenant_char_count().get("t1"),
        Some(&(size_hello + size_world))
    );
    assert_eq!(tree.get_tenant_char_count().get("t2"), Some(&t2_expected));
    assert_eq!(
        tree.match_prefix_with_counts("hello world!")
            .matched_char_count,
        "hello world".len()
    );
    assert_eq!(
        tree.prefix_match_tenant("hello world!", "t1"),
        "hello world"
    );

    tree.evict_by_tenant(&t1, 0);
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&0));
    assert_eq!(tree.get_tenant_char_count().get("t2"), Some(&t2_expected));
    assert_eq!(tree.total_char_size(), t2_expected);
    assert_eq!(tree.get_used_size_per_tenant().get("t1"), Some(&0));
    assert_eq!(
        tree.get_used_size_per_tenant().get("t2"),
        Some(&t2_expected)
    );
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello world!").as_deref(),
        Some("t2")
    );
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello there").as_deref(),
        Some("t2")
    );
    assert_eq!(tree.prefix_match_tenant("hello world", "t1"), "");

    <Tree as RadixTree>::evict(&tree, &t2, 0);
    assert!(tree.root.children.is_empty());
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello world"),
        None
    );
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "hello there"),
        None
    );
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&0));
    assert_eq!(tree.get_tenant_char_count().get("t2"), Some(&0));
    assert_eq!(tree.total_char_size(), 0);
}

#[test]
fn test_evict_by_tenant_detaches_empty_intermediate_ancestor_chain() {
    let tree = Tree::new();
    let t1: TenantId = Arc::from("t1");
    tree.insert_text("a", "t1");
    tree.insert_text("ab", "t1");

    let node_a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let removed = tree.remove_tenant_from_node(&node_a, &t1);
    tree.sub_tenant_chars(&t1, removed);
    assert!(node_a.tenant_last_access_time.is_empty());
    assert!(!node_a.children.is_empty());

    tree.evict_by_tenant(&t1, 0);
    assert!(tree.root.children.is_empty());
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "ab"), None);
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&0));
    assert_eq!(tree.total_char_size(), 0);
}

struct SetOnDrop<'a>(&'a AtomicBool);
impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn wait_until_or_done(done: &AtomicBool, pred: impl Fn() -> bool, msg: &str) {
    for _ in 0..2_000_000 {
        if pred() || done.load(Ordering::Acquire) {
            break;
        }
        thread::yield_now();
    }
    assert!(pred(), "{msg}");
}

fn wait_until_cleared(done: &AtomicBool, node: &NodeRef, tenant: &str) {
    wait_until_or_done(
        done,
        || !node.tenant_last_access_time.contains_key(tenant),
        "evictor finished or stalled without clearing expected tenant",
    );
}

fn parent_text_guarded(parent: &NodeRef, edge: char, child: &NodeRef) -> bool {
    let dashmap::try_result::TryResult::Present(_edge_guard) = parent.children.try_get(&edge)
    else {
        return false;
    };
    child.text.try_write().is_none()
}

fn assert_tree_prefix_closed_and_non_empty(tree: &Tree) {
    let mut stack: Vec<(NodeRef, NodeRef)> = tree
        .root
        .children
        .iter()
        .map(|c| (Arc::clone(&tree.root), Arc::clone(c.value())))
        .collect();
    while let Some((parent, node)) = stack.pop() {
        assert!(
            !node.tenant_last_access_time.is_empty(),
            "zero-tenant node {:?} left attached",
            node.text.read().as_str()
        );
        for entry in &node.tenant_last_access_time {
            assert!(
                parent.tenant_last_access_time.contains_key(entry.key()),
                "prefix closure broken: child {:?} has tenant {:?} missing from parent {:?}",
                node.text.read().as_str(),
                entry.key(),
                parent.text.read().as_str()
            );
        }
        for child in &node.children {
            stack.push((Arc::clone(&node), Arc::clone(child.value())));
        }
    }
    let counts = tree.get_tenant_char_count();
    for (tenant_name, count) in &counts {
        assert_eq!(
            *count,
            reachable_chars(tree, tenant_name),
            "char count mismatch for tenant {tenant_name}"
        );
    }
    assert_eq!(tree.total_char_size(), counts.values().sum::<usize>());
}

#[test]
fn test_evict_by_tenant_concurrent_insert_guards_and_stress() {
    let t1: TenantId = Arc::from("t1");
    let t2: TenantId = Arc::from("t2");
    let unit = 1 + NODE_WEIGHT;

    let tree = Tree::new();
    tree.insert_text("0", "t1");
    tree.insert_text("a", "t1");
    tree.insert_text("b", "t1");
    tree.insert_text("c", "t1");
    let node_0 = Arc::clone(tree.root.children.get(&'0').unwrap().value());
    let node_a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_a = node_a.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_by_tenant(&t1, 2 * unit);
        });
        wait_until_cleared(&done, &node_0, "t1");
        tree.insert_text("bx", "t1");
        drop(guard_a);
        evictor.join().unwrap();
    });
    assert!(!tree.root.children.contains_key(&'a'));
    assert!(!tree.root.children.contains_key(&'c'));
    assert_eq!(tree.prefix_match_tenant("bx", "t1"), "bx");
    assert_eq!(tree.tenant_char_size(&t1), reachable_chars(&tree, "t1"));
    assert_eq!(tree.total_char_size(), tree.tenant_char_size(&t1));

    let tree = Tree::new();
    tree.insert_text("0", "t1");
    tree.insert_text("p", "t1");
    tree.insert_text("px", "t1");
    tree.insert_text("q", "t1");
    let node_0 = Arc::clone(tree.root.children.get(&'0').unwrap().value());
    let node_p = Arc::clone(tree.root.children.get(&'p').unwrap().value());
    let node_px = Arc::clone(node_p.children.get(&'x').unwrap().value());
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_px = node_px.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_by_tenant(&t1, unit);
        });
        wait_until_cleared(&done, &node_0, "t1");
        assert!(node_px.tenant_last_access_time.remove("t1").is_some());
        tree.sub_tenant_chars(&t1, unit);
        drop(guard_px);
        evictor.join().unwrap();
    });
    assert!(!tree.root.children.contains_key(&'p'));
    assert_eq!(tree.prefix_match_tenant("q", "t1"), "q");
    assert_eq!(tree.tenant_char_size(&t1), reachable_chars(&tree, "t1"));

    let tree = Tree::new();
    tree.insert_text("p", "t1");
    tree.insert_text("px", "t1");
    tree.insert_text("q", "t1");
    tree.insert_text("px", "t2");
    let node_p = Arc::clone(tree.root.children.get(&'p').unwrap().value());
    let node_px = Arc::clone(node_p.children.get(&'x').unwrap().value());
    let t1_key = intern_tenant("t1");
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let parent_guard = node_px.parent.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_by_tenant(&t1, 2 * unit);
        });
        wait_until_cleared(&done, &node_px, "t1");
        let child_z = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(NodeText::new("z".to_string())),
            tenant_last_access_time: new_tenant_map(),
            parent: RwLock::new(Some(Arc::downgrade(&node_px))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(&node_px) as usize),
            last_tenant: RwLock::new(Some(t1_key.clone())),
            path_hash: AtomicU64::new(0),
        });
        child_z
            .tenant_last_access_time
            .insert(t1_key.clone(), get_epoch());
        node_px.children.insert('z', child_z);
        tree.add_tenant_chars(&t1_key, unit);
        drop(parent_guard);
        evictor.join().unwrap();
    });
    assert!(node_p.tenant_last_access_time.contains_key("t1"));
    assert!(!tree.root.children.contains_key(&'q'));
    assert_eq!(tree.tenant_char_size(&t1), reachable_chars(&tree, "t1"));
    assert_eq!(tree.tenant_char_size(&t2), reachable_chars(&tree, "t2"));

    let stress = Tree::new();
    let t2_prompts = ["shared-alpha", "shared-beta", "other-gamma"];
    for prompt in t2_prompts {
        stress.insert_text(prompt, "t2");
    }
    let prefixes = ["shared-alpha-", "shared-beta-", "solo-"];
    let barrier = Barrier::new(3);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let mut workers = Vec::new();
        for worker in 0..2 {
            let barrier = &barrier;
            let stress = &stress;
            workers.push(scope.spawn(move || {
                barrier.wait();
                for iter in 0..300 {
                    let prefix = prefixes[(iter + worker) % prefixes.len()];
                    stress.insert_text(&format!("{prefix}{worker}-{iter:04}"), "t1");
                }
            }));
        }
        let evictor = scope.spawn(|| {
            barrier.wait();
            let mut step = 0usize;
            while !done.load(Ordering::Acquire) {
                stress.evict_by_tenant(&t1, (step % 4) * (6 + NODE_WEIGHT));
                step += 1;
            }
        });
        {
            let _stop = SetOnDrop(&done);
            for worker in workers {
                worker.join().unwrap();
            }
        }
        evictor.join().unwrap();
    });
    let assert_no_empty_nodes = |root: &NodeRef| {
        let mut stack: Vec<_> = root.children.iter().map(|c| c.value().clone()).collect();
        while let Some(node) = stack.pop() {
            assert!(!node.is_empty(), "empty node left attached");
            for child in &node.children {
                stack.push(child.value().clone());
            }
        }
    };
    assert_no_empty_nodes(&stress.root);
    assert_eq!(stress.tenant_char_size(&t1), reachable_chars(&stress, "t1"));
    assert_eq!(stress.tenant_char_size(&t2), reachable_chars(&stress, "t2"));
    assert_eq!(
        stress.total_char_size(),
        stress.get_tenant_char_count().values().sum::<usize>()
    );
    for prompt in t2_prompts {
        assert_eq!(stress.prefix_match_tenant(prompt, "t2"), prompt);
    }
    stress.evict_by_tenant(&t1, 0);
    assert_no_empty_nodes(&stress.root);
    assert_eq!(stress.tenant_char_size(&t1), 0);
    assert_eq!(reachable_chars(&stress, "t1"), 0);
    stress.evict_by_tenant(&t2, 0);
    assert!(stress.root.children.is_empty());
    assert_eq!(stress.total_char_size(), 0);
}

#[test]
fn test_detach_empty_ancestors_retries_after_concurrent_split() {
    let t1: TenantId = Arc::from("t1");
    let t2_key = intern_tenant("t2");

    let direct = Tree::new();
    let hash = 0xfeed_face_cafe_0001;
    direct.insert_text_with_hash("alpha", "t1", hash);
    let alpha = Arc::clone(direct.root.children.get(&'a').unwrap().value());
    assert!(!direct.detach_if_empty(&direct.root, 'a', &alpha));
    assert!(direct.root.children.contains_key(&'a'));
    assert_eq!(direct.hashed_paths(), 1);
    let removed = direct.remove_tenant_from_node(&alpha, &t1);
    direct.sub_tenant_chars(&t1, removed);
    let decoy = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("alpha".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&direct.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&direct.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    assert!(!direct.detach_if_empty(&direct.root, 'a', &decoy));
    assert!(direct.root.children.contains_key(&'a'));
    assert!(direct.detach_if_empty(&direct.root, 'a', &alpha));
    assert!(direct.root.children.is_empty());
    assert_eq!(direct.hashed_paths(), 0);

    for (idx, (full, prefix, suffix)) in [("abcdef", "abc", "def"), ("aaab", "aa", "ab")]
        .into_iter()
        .enumerate()
    {
        let tree = Tree::new();
        let path_hash = 0xbeef_0000 + idx as u64 + 1;
        tree.insert_text_with_hash(full, "t1", path_hash);
        let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        let removed = tree.remove_tenant_from_node(&node, &t1);
        tree.sub_tenant_chars(&t1, removed);
        assert!(node.is_empty());

        let split_node = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(NodeText::new(prefix.to_string())),
            tenant_last_access_time: new_tenant_map(),
            parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
            last_tenant: RwLock::new(Some(t2_key.clone())),
            path_hash: AtomicU64::new(0),
        });
        split_node
            .tenant_last_access_time
            .insert(t2_key.clone(), get_epoch());
        let suffix_first = suffix.chars().next().unwrap();

        let done = AtomicBool::new(false);
        let returned = thread::scope(|scope| {
            let Entry::Occupied(mut entry) = tree.root.children.entry('a') else {
                panic!("expected 'a' edge");
            };
            let detacher = scope.spawn(|| {
                let _flag = SetOnDrop(&done);
                tree.detach_empty_ancestors(&node)
            });
            wait_until_or_done(
                &done,
                || Arc::strong_count(&tree.root) >= 2,
                "detacher did not block on root children entry",
            );
            split_node.children.insert(suffix_first, Arc::clone(&node));
            let mut text_guard = node.text.write();
            *node.parent.write() = Some(Arc::downgrade(&split_node));
            node.parent_ptr
                .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
            *text_guard = NodeText::new(suffix.to_string());
            drop(text_guard);
            tree.add_tenant_chars(&t2_key, prefix.chars().count() + NODE_WEIGHT);
            entry.insert(Arc::clone(&split_node));
            drop(entry);
            detacher.join().unwrap()
        });

        assert!(
            returned
                .as_ref()
                .is_some_and(|p| Arc::ptr_eq(p, &split_node)),
            "case ({full}): expected split_node as non-empty ancestor"
        );
        assert!(
            split_node.children.is_empty(),
            "case ({full}): empty split child must be detached"
        );
        assert_eq!(tree.hashed_paths(), 0);
        assert!(tree.entry_by_hash(path_hash).is_none());
        assert_eq!(tree.prefix_match_tenant(full, "t2"), prefix);
    }

    let repop = Tree::new();
    repop.insert_text("p", "t1");
    repop.insert_text("px", "t1");
    let node_p = Arc::clone(repop.root.children.get(&'p').unwrap().value());
    let node_x = Arc::clone(node_p.children.get(&'x').unwrap().value());
    let r1 = repop.remove_tenant_from_node(&node_x, &t1);
    let r2 = repop.remove_tenant_from_node(&node_p, &t1);
    repop.sub_tenant_chars(&t1, r1 + r2);
    let done = AtomicBool::new(false);
    let returned = thread::scope(|scope| {
        let entry = repop.root.children.entry('p');
        let detacher = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            repop.detach_empty_ancestors(&node_x)
        });
        wait_until_or_done(
            &done,
            || Arc::strong_count(&repop.root) >= 2,
            "detacher did not block on root children entry",
        );
        node_p
            .tenant_last_access_time
            .insert(t2_key.clone(), get_epoch());
        repop.add_tenant_chars(&t2_key, 1 + NODE_WEIGHT);
        drop(entry);
        detacher.join().unwrap()
    });
    assert!(returned.as_ref().is_some_and(|p| Arc::ptr_eq(p, &node_p)));
    assert!(repop.root.children.contains_key(&'p'));
    assert!(node_p.children.is_empty());
}

#[test]
fn test_evict_tenant_by_size_detaches_empty_split_and_ancestor_chain() {
    let t1: TenantId = Arc::from("t1");
    let t2_key = intern_tenant("t2");
    let tree = Tree::new();
    tree.insert_text("0", "t1");
    tree.insert_text_with_hash("abcdef", "t1", 0xbeef_1001);
    let node_0 = Arc::clone(tree.root.children.get(&'0').unwrap().value());
    let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("abc".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(Some(t2_key.clone())),
        path_hash: AtomicU64::new(0),
    });
    split_node
        .tenant_last_access_time
        .insert(t2_key.clone(), get_epoch());
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard = node.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_tenant_by_size(3 + NODE_WEIGHT);
        });
        wait_until_cleared(&done, &node_0, "t1");
        let Entry::Occupied(mut entry) = tree.root.children.entry('a') else {
            panic!("expected 'a' edge");
        };
        drop(guard);
        wait_until_cleared(&done, &node, "t1");
        split_node.children.insert('d', Arc::clone(&node));
        let mut text_guard = node.text.write();
        *node.parent.write() = Some(Arc::downgrade(&split_node));
        node.parent_ptr
            .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
        *text_guard = NodeText::new("def".to_string());
        drop(text_guard);
        tree.add_tenant_chars(&t2_key, 3 + NODE_WEIGHT);
        entry.insert(Arc::clone(&split_node));
        drop(entry);
        evictor.join().unwrap();
    });
    assert!(split_node.children.is_empty());
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "abcdef").as_deref(),
        Some("t2")
    );
    assert_eq!(tree.tenant_char_size(&t1), 0);
    assert_eq!(tree.hashed_paths(), 0);

    let chain = Tree::new();
    chain.insert_text("a", "t1");
    chain.insert_text("ab", "t1");
    let node_a = Arc::clone(chain.root.children.get(&'a').unwrap().value());
    let removed = chain.remove_tenant_from_node(&node_a, &t1);
    chain.sub_tenant_chars(&t1, removed);
    chain.evict_tenant_by_size(0);
    assert!(chain.root.children.is_empty());
    assert_eq!(chain.total_char_size(), 0);
}

#[test]
fn test_evict_by_tenant_rescans_and_promotes_across_split_and_competing_sweep() {
    let t1: TenantId = Arc::from("t1");
    let t2: TenantId = Arc::from("t2");
    let t2_key = intern_tenant("t2");
    let unit = 1 + NODE_WEIGHT;

    for with_sibling_q in [false, true] {
        let tree = Tree::new();
        tree.insert_text("0", "t1");
        tree.insert_text("p", "t1");
        tree.insert_text("pxy", "t1");
        if with_sibling_q {
            tree.insert_text("q", "t1");
        }
        let node_0 = Arc::clone(tree.root.children.get(&'0').unwrap().value());
        let node_p = Arc::clone(tree.root.children.get(&'p').unwrap().value());
        let node_xy = Arc::clone(node_p.children.get(&'x').unwrap().value());
        let split_px = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(NodeText::new("x".to_string())),
            tenant_last_access_time: new_tenant_map(),
            parent: RwLock::new(Some(Arc::downgrade(&node_p))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(&node_p) as usize),
            last_tenant: RwLock::new(Some(t2_key.clone())),
            path_hash: AtomicU64::new(0),
        });
        split_px
            .tenant_last_access_time
            .insert(t2_key.clone(), get_epoch());
        let child_z = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(NodeText::new("z".to_string())),
            tenant_last_access_time: new_tenant_map(),
            parent: RwLock::new(Some(Arc::downgrade(&split_px))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(&split_px) as usize),
            last_tenant: RwLock::new(Some(t2_key.clone())),
            path_hash: AtomicU64::new(0),
        });
        child_z
            .tenant_last_access_time
            .insert(t2_key.clone(), get_epoch());
        let budget = if with_sibling_q { unit } else { 0 };
        let done = AtomicBool::new(false);
        thread::scope(|scope| {
            let guard_xy = node_xy.text.write();
            let evictor = scope.spawn(|| {
                let _flag = SetOnDrop(&done);
                tree.evict_by_tenant(&t1, budget);
            });
            wait_until_cleared(&done, &node_0, "t1");
            let Entry::Occupied(mut entry) = node_p.children.entry('x') else {
                panic!("expected 'x' edge");
            };
            drop(guard_xy);
            wait_until_cleared(&done, &node_xy, "t1");
            split_px.children.insert('y', Arc::clone(&node_xy));
            split_px.children.insert('z', Arc::clone(&child_z));
            let mut text_guard = node_xy.text.write();
            *node_xy.parent.write() = Some(Arc::downgrade(&split_px));
            node_xy
                .parent_ptr
                .store(Arc::as_ptr(&split_px) as usize, Ordering::Release);
            *text_guard = NodeText::new("y".to_string());
            drop(text_guard);
            node_p
                .tenant_last_access_time
                .insert(t2_key.clone(), get_epoch());
            tree.add_tenant_chars(&t2_key, 3 * unit);
            entry.insert(Arc::clone(&split_px));
            drop(entry);
            evictor.join().unwrap();
        });
        assert!(!node_p.tenant_last_access_time.contains_key("t1"));
        assert!(!split_px.children.contains_key(&'y'));
        assert_eq!(tree.tenant_char_size(&t1), budget);
        assert_eq!(tree.tenant_char_size(&t1), reachable_chars(&tree, "t1"));
        assert_eq!(tree.tenant_char_size(&t2), reachable_chars(&tree, "t2"));
        assert_eq!(tree.prefix_match_tenant("pxz", "t2"), "pxz");
        if with_sibling_q {
            assert_eq!(tree.prefix_match_tenant("q", "t1"), "q");
        }
    }

    let sweep = Tree::new();
    sweep.insert_text("0", "t1");
    sweep.insert_text("p", "t1");
    sweep.insert_text("px", "t1");
    let node_0 = Arc::clone(sweep.root.children.get(&'0').unwrap().value());
    let node_p = Arc::clone(sweep.root.children.get(&'p').unwrap().value());
    let node_px = Arc::clone(node_p.children.get(&'x').unwrap().value());
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_px = node_px.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            sweep.evict_by_tenant(&t1, 0);
        });
        wait_until_cleared(&done, &node_0, "t1");
        assert!(node_px.tenant_last_access_time.remove("t1").is_some());
        assert!(node_p.children.remove(&'x').is_some());
        sweep.sub_tenant_chars(&t1, unit);
        drop(guard_px);
        evictor.join().unwrap();
    });
    assert!(sweep.root.children.is_empty());
    assert_eq!(sweep.tenant_char_size(&t1), 0);
    assert_eq!(reachable_chars(&sweep, "t1"), 0);
}

#[test]
fn test_evict_by_tenant_serializes_leaf_check_with_child_publication() {
    let t1: TenantId = Arc::from("t1");
    let t2: TenantId = Arc::from("t2");
    let t1_key = intern_tenant("t1");
    let unit = 1 + NODE_WEIGHT;

    let tree = Tree::new();
    tree.insert_text("a", "t1");
    tree.insert_text("0", "t1");
    tree.insert_text("b", "t1");
    tree.insert_text("b", "t2");
    tree.insert_text("c", "t1");
    let node_a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let node_0 = Arc::clone(tree.root.children.get(&'0').unwrap().value());
    let node_b = Arc::clone(tree.root.children.get(&'b').unwrap().value());
    let done = AtomicBool::new(false);
    let ins_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_0 = node_0.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_by_tenant(&t1, unit);
        });
        wait_until_cleared(&done, &node_a, "t1");
        let entry_x = node_b.children.entry('x');
        let inserter = scope.spawn(|| {
            let _flag = SetOnDrop(&ins_done);
            tree.insert_text("bx", "t1");
        });
        wait_until_or_done(
            &ins_done,
            || parent_text_guarded(&tree.root, 'b', &node_b),
            "inserter did not hold parent text guard across child entry",
        );
        drop(guard_0);
        wait_until_cleared(&done, &node_0, "t1");
        for _ in 0..64 {
            thread::yield_now();
        }
        assert!(node_b.tenant_last_access_time.contains_key("t1"));
        drop(entry_x);
        inserter.join().unwrap();
        evictor.join().unwrap();
    });
    assert!(node_b.tenant_last_access_time.contains_key("t1"));
    assert_eq!(tree.tenant_char_size(&t1), reachable_chars(&tree, "t1"));
    assert_tree_prefix_closed_and_non_empty(&tree);

    let restart = Tree::new();
    restart.insert_text("b", "t1");
    restart.insert_text("b", "t2");
    let node_b = Arc::clone(restart.root.children.get(&'b').unwrap().value());
    let removed = restart.remove_tenant_from_node(&node_b, &t1);
    restart.sub_tenant_chars(&t1, removed);
    restart.insert_from(
        "bx",
        Some((Arc::clone(&restart.root), 'b', Arc::clone(&node_b), 1)),
        t1_key.clone(),
        Naming::None,
    );
    assert!(node_b.tenant_last_access_time.contains_key("t1"));
    assert_eq!(restart.prefix_match_tenant("bx", "t1"), "bx");
    assert_eq!(
        restart.tenant_char_size(&t1),
        reachable_chars(&restart, "t1")
    );

    for _ in 0..8 {
        let fused_restart = Tree::new();
        fused_restart.insert_text("z", "t2");
        fused_restart.insert_text("za", "t1");
        fused_restart.insert_text("za", "t2");
        fused_restart.insert_text("zab", "t2");
        let node_z = Arc::clone(fused_restart.root.children.get(&'z').unwrap().value());
        let node_a = Arc::clone(node_z.children.get(&'a').unwrap().value());
        let removed_z = fused_restart.remove_tenant_from_node(&node_z, &t1);
        fused_restart.sub_tenant_chars(&t1, removed_z);
        let b1 = Barrier::new(2);
        let b2 = Barrier::new(2);
        let worker_done = AtomicBool::new(false);
        thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let _flag = SetOnDrop(&worker_done);
                fused_restart.match_and_insert_with("zab", |_| {
                    b1.wait();
                    b2.wait();
                    Some("t1")
                });
            });
            b1.wait();
            let guard_a = node_a.text.write();
            b2.wait();
            wait_until_or_done(
                &worker_done,
                || node_z.tenant_last_access_time.contains_key("t1"),
                "worker did not reattach t1 to parent before child check",
            );
            for _ in 0..64 {
                thread::yield_now();
            }
            assert!(node_a.tenant_last_access_time.remove("t1").is_some());
            fused_restart.sub_tenant_chars(&t1, unit);
            drop(guard_a);
            worker.join().unwrap();
        });
        assert!(node_a.tenant_last_access_time.contains_key("t1"));
        assert_eq!(fused_restart.prefix_match_tenant("zab", "t1"), "zab");
        assert_eq!(
            fused_restart.tenant_char_size(&t1),
            reachable_chars(&fused_restart, "t1")
        );
    }

    let fused_evict = Tree::new();
    fused_evict.insert_text("a", "t1");
    fused_evict.insert_text("ab", "t2");
    fused_evict.match_and_insert_with("ab", |_| {
        fused_evict.evict_by_tenant(&t1, 0);
        Some("t1")
    });
    assert_eq!(fused_evict.prefix_match_tenant("ab", "t1"), "ab");
    assert_eq!(
        fused_evict.tenant_char_size(&t1),
        reachable_chars(&fused_evict, "t1")
    );
    assert_eq!(
        fused_evict.total_char_size(),
        fused_evict.get_tenant_char_count().values().sum::<usize>()
    );
    assert_tree_prefix_closed_and_non_empty(&fused_evict);

    let fused_detach = Tree::new();
    fused_detach.insert_text("ab", "t1");
    fused_detach.match_and_insert_with("ab", |_| {
        fused_detach.evict_by_tenant(&t1, 0);
        Some("t1")
    });
    assert_eq!(fused_detach.prefix_match_tenant("ab", "t1"), "ab");
    assert_eq!(
        fused_detach.tenant_char_size(&t1),
        reachable_chars(&fused_detach, "t1")
    );
    assert_tree_prefix_closed_and_non_empty(&fused_detach);

    let fused_split = Tree::new();
    fused_split.insert_text("a", "t1");
    fused_split.insert_text("abx", "t2");
    fused_split.match_and_insert_with("abx", |_| {
        fused_split.insert_text("aby", "t2");
        Some("t1")
    });
    assert_eq!(fused_split.prefix_match_tenant("abx", "t1"), "abx");
    assert_eq!(fused_split.prefix_match_tenant("aby", "t2"), "aby");
    assert_eq!(
        fused_split.tenant_char_size(&t1),
        reachable_chars(&fused_split, "t1")
    );
    assert_eq!(
        fused_split.tenant_char_size(&t2),
        reachable_chars(&fused_split, "t2")
    );
    assert_eq!(
        fused_split.total_char_size(),
        fused_split.get_tenant_char_count().values().sum::<usize>()
    );
    assert_tree_prefix_closed_and_non_empty(&fused_split);

    let race = Tree::new();
    race.insert_text("b", "t2");
    let barrier = Barrier::new(2);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let inserter = scope.spawn(|| {
            let _stop = SetOnDrop(&done);
            barrier.wait();
            for iter in 0..400 {
                race.insert_text("b", "t1");
                if iter % 2 == 0 {
                    race.insert_text("bx", "t1");
                } else {
                    race.match_and_insert("bx", "t1");
                }
            }
        });
        let evictor = scope.spawn(|| {
            barrier.wait();
            while !done.load(Ordering::Acquire) {
                race.evict_by_tenant(&t1, 0);
            }
        });
        inserter.join().unwrap();
        evictor.join().unwrap();
    });
    if let Some(node_b) = race.root.children.get(&'b').map(|e| Arc::clone(e.value())) {
        if node_b
            .children
            .get(&'x')
            .is_some_and(|x| x.value().tenant_last_access_time.contains_key("t1"))
        {
            assert!(node_b.tenant_last_access_time.contains_key("t1"));
        }
    }
    assert_eq!(race.tenant_char_size(&t1), reachable_chars(&race, "t1"));
    assert_ne!(
        <Tree as RadixTree>::prefix_match(&race, "b").as_deref(),
        Some("empty")
    );
}

#[test]
fn test_evict_skips_unpublished_split_parent_and_guards_final_stamp() {
    let t1: TenantId = Arc::from("t1");
    let t2: TenantId = Arc::from("t2");
    let t1_key = intern_tenant("t1");
    let t2_key = intern_tenant("t2");
    let unit = 1 + NODE_WEIGHT;

    let tree = Tree::new();
    tree.insert_text("ab", "t1");
    tree.insert_text("ab", "t2");
    let node_ab = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let split_node = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("a".to_string())),
        tenant_last_access_time: node_ab.tenant_last_access_time.clone(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(Some(t1_key.clone())),
        path_hash: AtomicU64::new(0),
    });
    tree.add_tenant_chars(&t1_key, NODE_WEIGHT);
    tree.add_tenant_chars(&t2_key, NODE_WEIGHT);
    split_node.children.insert('b', Arc::clone(&node_ab));
    {
        let mut text_guard = node_ab.text.write();
        *node_ab.parent.write() = Some(Arc::downgrade(&split_node));
        node_ab
            .parent_ptr
            .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
        *text_guard = NodeText::new("b".to_string());
    }

    tree.evict_by_tenant(&t1, 0);
    assert!(!node_ab.tenant_last_access_time.contains_key("t1"));
    assert!(split_node.tenant_last_access_time.contains_key("t1"));
    assert_eq!(tree.tenant_char_size(&t1), unit);

    tree.root.children.insert('a', Arc::clone(&split_node));
    tree.evict_by_tenant(&t1, 0);
    assert!(!split_node.tenant_last_access_time.contains_key("t1"));
    assert_eq!(tree.tenant_char_size(&t1), 0);
    assert_eq!(reachable_chars(&tree, "t1"), 0);
    assert_eq!(tree.tenant_char_size(&t2), reachable_chars(&tree, "t2"));

    let stamp_guard = Tree::new();
    stamp_guard.insert_text("a", "t2");
    let node_a = Arc::clone(stamp_guard.root.children.get(&'a').unwrap().value());
    stamp_guard.insert_from(
        "",
        Some((Arc::clone(&stamp_guard.root), 'a', Arc::clone(&node_a), 0)),
        t1_key.clone(),
        Naming::Newest(0x9999),
    );
    assert!(!node_a.tenant_last_access_time.contains_key("t1"));
    assert_eq!(stamp_guard.hashed_paths(), 1);
    assert!(stamp_guard.insert_tenant_by_hash(0x9999, "t3"));
    assert_eq!(stamp_guard.tenant_char_size(&t1), 0);
    let t2: TenantId = Arc::from("t2");
    let t3: TenantId = Arc::from("t3");
    stamp_guard.evict_by_tenant(&t2, 0);
    stamp_guard.evict_by_tenant(&t3, 0);
    assert!(stamp_guard.root.children.is_empty());
    assert_eq!(stamp_guard.hashed_paths(), 0);
    stamp_guard.insert_from(
        "",
        Some((Arc::clone(&stamp_guard.root), 'a', Arc::clone(&node_a), 0)),
        t1_key.clone(),
        Naming::Newest(0x8888),
    );
    assert!(!node_a.tenant_last_access_time.contains_key("t1"));
    assert_eq!(stamp_guard.hashed_paths(), 0);
    assert!(!stamp_guard.insert_tenant_by_hash(0x8888, "t3"));

    let race = Tree::new();
    let barrier = Barrier::new(2);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let _stop = SetOnDrop(&done);
            barrier.wait();
            for iter in 0..300 {
                race.insert_text("ab", "t2");
                race.insert_text("ab", "t1");
                if iter % 2 == 0 {
                    race.insert_text("a", "t1");
                } else {
                    race.match_and_insert("a", "t1");
                }
            }
        });
        let evictor = scope.spawn(|| {
            barrier.wait();
            while !done.load(Ordering::Acquire) {
                race.evict_by_tenant(&t1, 0);
            }
        });
        writer.join().unwrap();
        evictor.join().unwrap();
    });
    assert_eq!(race.tenant_char_size(&t1), reachable_chars(&race, "t1"));
    assert_eq!(race.tenant_char_size(&t2), reachable_chars(&race, "t2"));
    assert_eq!(
        race.total_char_size(),
        race.get_tenant_char_count().values().sum::<usize>()
    );
}

#[test]
fn test_prefix_match_tenant_alter_never_reinserts_evicted_tenant() {
    let t1: TenantId = Arc::from("t1");
    let tree = Tree::new();
    tree.insert_text("hello", "t1");
    tree.insert_text("hello", "t2");
    tree.evict_by_tenant(&t1, 0);
    assert_eq!(tree.prefix_match_tenant("hello", "t1"), "");
    assert!(!tree
        .root
        .children
        .get(&'h')
        .unwrap()
        .tenant_last_access_time
        .contains_key("t1"));
    assert_tree_prefix_closed_and_non_empty(&tree);

    let barrier = Barrier::new(3);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let _stop = SetOnDrop(&done);
            barrier.wait();
            for _ in 0..300 {
                tree.insert_text("hello", "t1");
                tree.evict_by_tenant(&t1, 0);
            }
        });
        let matcher = scope.spawn(|| {
            barrier.wait();
            while !done.load(Ordering::Acquire) {
                let _ = tree.prefix_match_tenant("hello", "t1");
            }
        });
        let evictor = scope.spawn(|| {
            barrier.wait();
            while !done.load(Ordering::Acquire) {
                tree.evict_by_tenant(&t1, 0);
            }
        });
        writer.join().unwrap();
        matcher.join().unwrap();
        evictor.join().unwrap();
    });
    assert_tree_prefix_closed_and_non_empty(&tree);
}

#[test]
fn test_hashed_insert_holds_stamp_across_hash_publication() {
    let t1: TenantId = Arc::from("t1");
    let path_hash = 0x51a9_0001u64;

    for use_fused in [false, true] {
        let tree = Tree::new();
        tree.insert_text("hello", "t1");
        let node_h = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        let ins_done = AtomicBool::new(false);
        let evict_done = AtomicBool::new(false);
        thread::scope(|scope| {
            let hash_guard = tree.hashed.entry(path_hash);
            let base_weak = Arc::weak_count(&node_h);
            let inserter = scope.spawn(|| {
                let _flag = SetOnDrop(&ins_done);
                if use_fused {
                    tree.match_and_insert_with_hash("hello", Some(path_hash), |_| Some("t1"));
                } else {
                    tree.insert_text_with_hash("hello", "t1", path_hash);
                }
            });
            wait_until_or_done(
                &ins_done,
                || {
                    Arc::weak_count(&node_h) > base_weak
                        && matches!(
                            node_h.tenant_last_access_time.try_get("t1"),
                            dashmap::try_result::TryResult::Locked
                        )
                },
                "inserter must hold stamp guard across hash publication",
            );
            let evictor = scope.spawn(|| {
                let _flag = SetOnDrop(&evict_done);
                tree.evict_by_tenant(&t1, 0);
            });
            for _ in 0..64 {
                thread::yield_now();
            }
            assert!(!evict_done.load(Ordering::Acquire));
            assert!(tree.root.children.contains_key(&'h'));
            drop(hash_guard);
            inserter.join().unwrap();
            evictor.join().unwrap();
        });
        assert!(tree.root.children.is_empty());
        assert_eq!(tree.hashed_paths(), 0);
        assert!(tree.entry_by_hash(path_hash).is_none());
        assert_eq!(tree.tenant_char_size(&t1), 0);

        tree.insert_text_with_hash("hello", "t1", path_hash);
        assert_eq!(tree.hashed_paths(), 1);
        assert_eq!(
            tree.entry_by_hash(path_hash).map(|(p, _)| p),
            Some("hello".to_string())
        );
    }

    let race = Tree::new();
    let barrier = Barrier::new(2);
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let _stop = SetOnDrop(&done);
            barrier.wait();
            for iter in 0..250 {
                race.insert_text("hello", "t1");
                if iter % 2 == 0 {
                    race.insert_text_with_hash("hello", "t1", path_hash);
                } else {
                    race.match_and_insert_with_hash("hello", Some(path_hash), |_| Some("t1"));
                }
            }
        });
        let evictor = scope.spawn(|| {
            barrier.wait();
            while !done.load(Ordering::Acquire) {
                race.evict_by_tenant(&t1, 0);
                race.insert_text_with_hash("hello", "t1", path_hash);
            }
        });
        writer.join().unwrap();
        evictor.join().unwrap();
    });
    race.insert_text_with_hash("hello", "t1", path_hash);
    assert_eq!(
        race.entry_by_hash(path_hash).map(|(p, _)| p),
        Some("hello".to_string())
    );
    race.evict_by_tenant(&t1, 0);
    assert_eq!(race.hashed_paths(), 0);
    assert!(race.entry_by_hash(path_hash).is_none());
}

#[test]
fn test_evict_by_tenant_wide_shared_prefix_tracks_witnesses_linearly() {
    let t: TenantId = Arc::from("T");
    let u: TenantId = Arc::from("U");
    let n = 256usize;
    let unit = 1 + NODE_WEIGHT;

    let tree = Tree::new();
    for i in 0..n {
        let ch_u = char::from_u32(0x4E00 + i as u32).unwrap();
        let ch_tu = char::from_u32(0x5E00 + i as u32).unwrap();
        tree.insert_text(&format!("p{ch_u}"), "U");
        tree.insert_text(&format!("p{ch_tu}"), "U");
        tree.insert_text(&format!("p{ch_tu}"), "T");
    }

    EVICT_CHILD_PROBES.set(0);
    EVICT_ANCESTOR_PROBES.set(0);
    tree.evict_by_tenant(&t, 10 * unit + unit);
    assert_eq!(
        EVICT_CHILD_PROBES.get(),
        0,
        "partial eviction on wide prefix must not rescan parent children while witnesses remain"
    );
    assert!(
        EVICT_ANCESTOR_PROBES.get() <= 2 * n,
        "wide-prefix ancestor probes ({}) must be O(N)",
        EVICT_ANCESTOR_PROBES.get()
    );
    assert_eq!(tree.tenant_char_size(&t), 11 * unit);
    assert_tree_prefix_closed_and_non_empty(&tree);

    EVICT_CHILD_PROBES.set(0);
    EVICT_ANCESTOR_PROBES.set(0);
    tree.evict_by_tenant(&t, 0);
    let probes = EVICT_CHILD_PROBES.get();
    assert!(
        probes > 0 && probes <= 6 * n,
        "wide-prefix eviction probes ({probes}) must be O(N), not O(N^2)"
    );
    assert!(
        EVICT_ANCESTOR_PROBES.get() <= 2 * n,
        "wide-prefix ancestor probes ({}) must be O(N)",
        EVICT_ANCESTOR_PROBES.get()
    );
    assert_eq!(tree.tenant_char_size(&t), 0);
    assert_eq!(tree.prefix_match_tenant("p", "T"), "");
    assert_eq!(tree.tenant_char_size(&u), reachable_chars(&tree, "U"));
    for i in 0..n {
        let ch_u = char::from_u32(0x4E00 + i as u32).unwrap();
        let ch_tu = char::from_u32(0x5E00 + i as u32).unwrap();
        assert_eq!(
            tree.prefix_match_tenant(&format!("p{ch_u}"), "U"),
            format!("p{ch_u}")
        );
        assert_eq!(
            tree.prefix_match_tenant(&format!("p{ch_tu}"), "U"),
            format!("p{ch_tu}")
        );
    }
    assert_tree_prefix_closed_and_non_empty(&tree);

    let full = Tree::new();
    for i in 0..n {
        let ch_u = char::from_u32(0x4E00 + i as u32).unwrap();
        let ch_tu = char::from_u32(0x5E00 + i as u32).unwrap();
        full.insert_text(&format!("p{ch_u}"), "U");
        full.insert_text(&format!("p{ch_tu}"), "U");
        full.insert_text(&format!("p{ch_tu}"), "T");
    }
    EVICT_CHILD_PROBES.set(0);
    EVICT_ANCESTOR_PROBES.set(0);
    full.evict_by_tenant(&t, 0);
    let full_probes = EVICT_CHILD_PROBES.get();
    assert!(
        full_probes > 0 && full_probes <= 6 * n,
        "full wide-prefix eviction probes ({full_probes}) must be O(N), not O(N^2)"
    );
    assert!(
        EVICT_ANCESTOR_PROBES.get() <= 2 * n,
        "full wide-prefix ancestor probes ({}) must be O(N)",
        EVICT_ANCESTOR_PROBES.get()
    );
    assert_eq!(full.tenant_char_size(&t), 0);
    assert_tree_prefix_closed_and_non_empty(&full);

    let mut gap_nodes = Vec::with_capacity(1 + 2 * n);
    gap_nodes.push(SnapshotNode {
        edge: String::new(),
        tenants: vec![("T".to_string(), 1), ("U".to_string(), 1)],
        child_count: 1,
    });
    for i in 0..n {
        gap_nodes.push(SnapshotNode {
            edge: "u".to_string(),
            tenants: vec![("U".to_string(), (i + 2) as u64)],
            child_count: if i + 1 < n { 1 } else { n as u32 },
        });
    }
    for i in 0..n {
        let ch = char::from_u32(0x6000 + i as u32).unwrap();
        gap_nodes.push(SnapshotNode {
            edge: ch.to_string(),
            tenants: vec![("T".to_string(), (i + 1) as u64)],
            child_count: 0,
        });
    }
    let gap_snap = TreeSnapshot { nodes: gap_nodes };
    let gap_tree = Tree::from_snapshot(&gap_snap);
    EVICT_CHILD_PROBES.set(0);
    EVICT_ANCESTOR_PROBES.set(0);
    gap_tree.evict_by_tenant(&t, 0);
    let gap_anc = EVICT_ANCESTOR_PROBES.get();
    assert!(
        gap_anc > 0 && gap_anc <= 3 * n,
        "gap-chain ancestor probes ({gap_anc}) must be O(N), not O(N^2)"
    );
    assert_eq!(EVICT_CHILD_PROBES.get(), 0);
    assert_eq!(gap_tree.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&gap_tree, "T"), 0);
    assert_eq!(
        gap_tree.tenant_char_size(&u),
        reachable_chars(&gap_tree, "U")
    );

    let gap_by_size = Tree::from_snapshot(&gap_snap);
    EVICT_ANCESTOR_PROBES.set(0);
    gap_by_size.evict_tenant_by_size(n * unit);
    let gap_size_anc = EVICT_ANCESTOR_PROBES.get();
    assert!(
        gap_size_anc > 0 && gap_size_anc <= 3 * n,
        "evict_tenant_by_size gap ancestor probes ({gap_size_anc}) must be O(N)"
    );
    assert_eq!(gap_by_size.tenant_char_size(&t), 0);
    assert_eq!(
        gap_by_size.tenant_char_size(&u),
        reachable_chars(&gap_by_size, "U")
    );

    let mut stair_nodes = Vec::with_capacity(1 + 2 * n);
    stair_nodes.push(SnapshotNode {
        edge: String::new(),
        tenants: vec![("T".to_string(), 1), ("U".to_string(), 1)],
        child_count: 1,
    });
    for i in 0..n {
        stair_nodes.push(SnapshotNode {
            edge: "u".to_string(),
            tenants: vec![("U".to_string(), (i + 2) as u64)],
            child_count: if i + 1 < n { 2 } else { 1 },
        });
        stair_nodes.push(SnapshotNode {
            edge: "t".to_string(),
            tenants: vec![("T".to_string(), (i + 1) as u64)],
            child_count: 0,
        });
    }
    let stair_tree = Tree::from_snapshot(&TreeSnapshot { nodes: stair_nodes });
    EVICT_ANCESTOR_PROBES.set(0);
    stair_tree.evict_by_tenant(&t, 0);
    let stair_anc = EVICT_ANCESTOR_PROBES.get();
    assert!(
        stair_anc > 0 && stair_anc <= 3 * n,
        "staircase gap ancestor probes ({stair_anc}) must be O(N), not O(N^2)"
    );
    assert_eq!(stair_tree.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&stair_tree, "T"), 0);
    assert_eq!(
        stair_tree.tenant_char_size(&u),
        reachable_chars(&stair_tree, "U")
    );

    let m = 64usize;
    let build_reval_tree = || {
        let mut nodes = Vec::with_capacity(3 + 4 * m);
        nodes.push(SnapshotNode {
            edge: String::new(),
            tenants: vec![("T".to_string(), 1), ("U".to_string(), 1)],
            child_count: 1,
        });
        nodes.push(SnapshotNode {
            edge: "b".to_string(),
            tenants: vec![("T".to_string(), 1000), ("U".to_string(), 1)],
            child_count: 2,
        });
        nodes.push(SnapshotNode {
            edge: "x".to_string(),
            tenants: vec![("T".to_string(), 900)],
            child_count: 0,
        });
        for i in 0..m {
            nodes.push(SnapshotNode {
                edge: "v".to_string(),
                tenants: vec![("U".to_string(), (i + 2) as u64)],
                child_count: 1,
            });
        }
        nodes.push(SnapshotNode {
            edge: "a".to_string(),
            tenants: vec![("T".to_string(), 500), ("U".to_string(), 2)],
            child_count: 1,
        });
        for i in 0..m {
            nodes.push(SnapshotNode {
                edge: "u".to_string(),
                tenants: vec![("U".to_string(), (i + 2) as u64)],
                child_count: if i + 1 < m { 1 } else { (2 * m) as u32 },
            });
        }
        for i in 0..m {
            let ch = char::from_u32(0x6100 + i as u32).unwrap();
            nodes.push(SnapshotNode {
                edge: ch.to_string(),
                tenants: vec![("T".to_string(), (i + 1) as u64)],
                child_count: 0,
            });
        }
        for i in 0..m {
            let ch = char::from_u32(0x6200 + i as u32).unwrap();
            nodes.push(SnapshotNode {
                edge: ch.to_string(),
                tenants: vec![("T".to_string(), (601 + i) as u64)],
                child_count: 0,
            });
        }
        Tree::from_snapshot(&TreeSnapshot { nodes })
    };
    let reval = build_reval_tree();
    EVICT_CHILD_PROBES.set(0);
    EVICT_ANCESTOR_PROBES.set(0);
    reval.evict_by_tenant(&t, 2 * unit);
    let partial_anc = EVICT_ANCESTOR_PROBES.get();
    assert!(
        partial_anc > 0 && partial_anc <= 6 * (2 * m),
        "revalidated gap ancestor probes ({partial_anc}) must be O(N), not O(N^2)"
    );
    assert_eq!(EVICT_CHILD_PROBES.get(), 2);
    assert_eq!(reval.tenant_char_size(&t), 2 * unit);
    assert_eq!(reval.prefix_match_tenant("bx", "T"), "bx");
    reval.evict_by_tenant(&t, 0);
    assert_eq!(reval.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&reval, "T"), 0);
    assert_eq!(reval.tenant_char_size(&u), reachable_chars(&reval, "U"));

    let split_tree = Tree::new();
    split_tree.insert_text("p0", "T");
    split_tree.insert_text("pab", "T");
    split_tree.insert_text("pxy", "T");
    let node_p = Arc::clone(split_tree.root.children.get(&'p').unwrap().value());
    let node_0 = Arc::clone(node_p.children.get(&'0').unwrap().value());
    let node_ab = Arc::clone(node_p.children.get(&'a').unwrap().value());
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_ab = node_ab.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            split_tree.evict_by_tenant(&t, 2 * unit);
        });
        wait_until_cleared(&done, &node_0, "T");
        split_tree.insert_text("pxz", "U");
        drop(guard_ab);
        evictor.join().unwrap();
    });
    assert_eq!(split_tree.prefix_match_tenant("px", "T"), "px");
    assert_eq!(split_tree.prefix_match_tenant("pxy", "T"), "px");
    assert_eq!(split_tree.prefix_match_tenant("pxz", "U"), "pxz");
    assert_tree_prefix_closed_and_non_empty(&split_tree);
    split_tree.evict_by_tenant(&t, 0);
    assert_eq!(split_tree.tenant_char_size(&t), 0);
    assert_eq!(split_tree.prefix_match_tenant("pxz", "U"), "pxz");
    assert_tree_prefix_closed_and_non_empty(&split_tree);
}

#[test]
fn test_evict_tenant_by_size_stacked_gap_chain_is_linear() {
    let t: TenantId = Arc::from("T");
    let u: TenantId = Arc::from("U");
    let unit = 1 + NODE_WEIGHT;
    let k = 256usize;

    let mut nodes = Vec::with_capacity(2 + 2 * k);
    nodes.push(SnapshotNode {
        edge: String::new(),
        tenants: vec![("T".to_string(), 1), ("U".to_string(), 1)],
        child_count: 1,
    });
    for i in 0..k {
        nodes.push(SnapshotNode {
            edge: "a".to_string(),
            tenants: vec![
                ("T".to_string(), (k + 1 - i) as u64),
                ("U".to_string(), 10_000),
            ],
            child_count: 1,
        });
        nodes.push(SnapshotNode {
            edge: "g".to_string(),
            tenants: vec![("U".to_string(), 10_000)],
            child_count: 1,
        });
    }
    nodes.push(SnapshotNode {
        edge: "l".to_string(),
        tenants: vec![("T".to_string(), 1)],
        child_count: 0,
    });
    let tree = Tree::from_snapshot(&TreeSnapshot { nodes });

    EVICT_ANCESTOR_PROBES.set(0);
    EVICT_CHILD_PROBES.set(0);
    tree.evict_tenant_by_size(2 * k * unit);
    assert_eq!(EVICT_ANCESTOR_PROBES.get(), k);
    assert_eq!(EVICT_CHILD_PROBES.get(), 2 * k);
    assert_eq!(tree.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&tree, "T"), 0);
    assert_eq!(tree.tenant_char_size(&u), 2 * k * unit);
    assert_eq!(reachable_chars(&tree, "U"), 2 * k * unit);
    assert_eq!(tree.total_char_size(), 2 * k * unit);

    let m = 64usize;
    for with_top_b in [true, false] {
        let mut wnodes = Vec::with_capacity(3 + 4 * m);
        wnodes.push(SnapshotNode {
            edge: String::new(),
            tenants: vec![("T".to_string(), 1), ("U".to_string(), 1)],
            child_count: 1,
        });
        if with_top_b {
            wnodes.push(SnapshotNode {
                edge: "b".to_string(),
                tenants: vec![("T".to_string(), 9_000), ("U".to_string(), 10_000)],
                child_count: 2,
            });
            wnodes.push(SnapshotNode {
                edge: "y".to_string(),
                tenants: vec![("T".to_string(), 9_001)],
                child_count: 0,
            });
        }
        for i in 0..m {
            wnodes.push(SnapshotNode {
                edge: "a".to_string(),
                tenants: vec![
                    ("T".to_string(), (2 * (m - i)) as u64),
                    ("U".to_string(), 10_000),
                ],
                child_count: 2,
            });
            wnodes.push(SnapshotNode {
                edge: "x".to_string(),
                tenants: vec![("T".to_string(), (2 * (m - i) - 1) as u64)],
                child_count: 0,
            });
            wnodes.push(SnapshotNode {
                edge: "g".to_string(),
                tenants: vec![("U".to_string(), 10_000)],
                child_count: if i + 1 < m { 1 } else { m as u32 },
            });
        }
        for j in 0..m {
            let ch = char::from_u32(0x6300 + j as u32).unwrap();
            wnodes.push(SnapshotNode {
                edge: ch.to_string(),
                tenants: vec![("T".to_string(), (1_000 + j) as u64)],
                child_count: 0,
            });
        }
        let wtree = Tree::from_snapshot(&TreeSnapshot { nodes: wnodes });
        let u_count = 2 * m + usize::from(with_top_b);
        let surviving_t = if with_top_b { 2 } else { 0 };

        EVICT_ANCESTOR_PROBES.set(0);
        EVICT_CHILD_PROBES.set(0);
        wtree.evict_tenant_by_size((u_count + surviving_t) * unit);
        let expected_w_anc = if with_top_b { 7 * m - 2 } else { 6 * m - 3 };
        assert_eq!(EVICT_ANCESTOR_PROBES.get(), expected_w_anc);
        assert_eq!(EVICT_CHILD_PROBES.get(), 3 * m);
        assert_eq!(wtree.tenant_char_size(&t), surviving_t * unit);
        assert_eq!(reachable_chars(&wtree, "T"), surviving_t * unit);
        assert_eq!(wtree.tenant_char_size(&u), u_count * unit);
        assert_eq!(reachable_chars(&wtree, "U"), u_count * unit);
    }
}

#[test]
fn test_evict_tenant_by_size_wide_gap_ancestor_is_linear() {
    let t: TenantId = Arc::from("T");
    let u: TenantId = Arc::from("U");
    let unit = 1 + NODE_WEIGHT;
    let n = 256usize;

    let mut nodes = Vec::with_capacity(3 + 2 * n);
    nodes.push(SnapshotNode {
        edge: String::new(),
        tenants: vec![("T".to_string(), 1), ("U".to_string(), 1)],
        child_count: 1,
    });
    nodes.push(SnapshotNode {
        edge: "p".to_string(),
        tenants: vec![("T".to_string(), 10_000), ("U".to_string(), 20_000)],
        child_count: (n + 1) as u32,
    });
    nodes.push(SnapshotNode {
        edge: "u".to_string(),
        tenants: vec![("U".to_string(), 20_000)],
        child_count: 0,
    });
    for i in 0..n {
        let ch = char::from_u32(0x4E00 + i as u32).unwrap();
        nodes.push(SnapshotNode {
            edge: ch.to_string(),
            tenants: vec![("U".to_string(), 20_000)],
            child_count: 1,
        });
        nodes.push(SnapshotNode {
            edge: "l".to_string(),
            tenants: vec![("T".to_string(), (i + 1) as u64)],
            child_count: 0,
        });
    }
    let tree = Tree::from_snapshot(&TreeSnapshot { nodes });

    EVICT_ANCESTOR_PROBES.set(0);
    EVICT_CHILD_PROBES.set(0);
    tree.evict_tenant_by_size((n + 2) * unit);
    assert_eq!(EVICT_ANCESTOR_PROBES.get(), n);
    assert_eq!(EVICT_CHILD_PROBES.get(), 2 * (n + 1));
    assert_eq!(tree.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&tree, "T"), 0);
    assert_eq!(tree.tenant_char_size(&u), (n + 2) * unit);
    assert_eq!(reachable_chars(&tree, "U"), (n + 2) * unit);

    let mut wnodes = Vec::with_capacity(3 + 3 * n);
    wnodes.push(SnapshotNode {
        edge: String::new(),
        tenants: vec![("T".to_string(), 1), ("U".to_string(), 1)],
        child_count: 1,
    });
    wnodes.push(SnapshotNode {
        edge: "p".to_string(),
        tenants: vec![("T".to_string(), 10_000), ("U".to_string(), 20_000)],
        child_count: (2 * n + 1) as u32,
    });
    for i in 0..n {
        let ch_u = char::from_u32(0x4E00 + i as u32).unwrap();
        wnodes.push(SnapshotNode {
            edge: ch_u.to_string(),
            tenants: vec![("U".to_string(), 20_000)],
            child_count: 0,
        });
    }
    for i in 0..n {
        let ch_tu = char::from_u32(0x5E00 + i as u32).unwrap();
        wnodes.push(SnapshotNode {
            edge: ch_tu.to_string(),
            tenants: vec![
                ("T".to_string(), (1_000 + i) as u64),
                ("U".to_string(), 20_000),
            ],
            child_count: 0,
        });
    }
    wnodes.push(SnapshotNode {
        edge: "g".to_string(),
        tenants: vec![("U".to_string(), 20_000)],
        child_count: n as u32,
    });
    for i in 0..n {
        let ch_l = char::from_u32(0x6E00 + i as u32).unwrap();
        wnodes.push(SnapshotNode {
            edge: ch_l.to_string(),
            tenants: vec![("T".to_string(), (i + 1) as u64)],
            child_count: 0,
        });
    }
    let wtree = Tree::from_snapshot(&TreeSnapshot { nodes: wnodes });
    let u_count = 2 * n + 2;

    EVICT_ANCESTOR_PROBES.set(0);
    EVICT_CHILD_PROBES.set(0);
    wtree.evict_tenant_by_size((u_count + 11) * unit);
    assert_eq!(EVICT_CHILD_PROBES.get(), 0);
    assert_eq!(EVICT_ANCESTOR_PROBES.get(), 3 * n - 10);
    assert_eq!(wtree.tenant_char_size(&t), 11 * unit);

    EVICT_ANCESTOR_PROBES.set(0);
    EVICT_CHILD_PROBES.set(0);
    wtree.evict_tenant_by_size(u_count * unit);
    assert_eq!(EVICT_ANCESTOR_PROBES.get(), 10);
    assert_eq!(EVICT_CHILD_PROBES.get(), 3 * (2 * n + 1));
    assert_eq!(wtree.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&wtree, "T"), 0);
    assert_eq!(wtree.tenant_char_size(&u), u_count * unit);
    assert_eq!(reachable_chars(&wtree, "U"), u_count * unit);
}

#[test]
fn test_evict_tenant_by_size_multi_tenant_gap_chain_is_linear() {
    let u: TenantId = Arc::from("U");
    let unit = 1 + NODE_WEIGHT;
    let n = 256usize;

    let mut root_tenants = Vec::with_capacity(n + 1);
    root_tenants.push(("U".to_string(), 1));
    for i in 0..n {
        root_tenants.push((format!("T_{i}"), 1));
    }
    let mut nodes = Vec::with_capacity(1 + 2 * n);
    nodes.push(SnapshotNode {
        edge: String::new(),
        tenants: root_tenants,
        child_count: 1,
    });
    for i in 0..n {
        nodes.push(SnapshotNode {
            edge: "u".to_string(),
            tenants: vec![("U".to_string(), (10_000 + i) as u64)],
            child_count: if i + 1 < n { 1 } else { n as u32 },
        });
    }
    for i in 0..n {
        let ch = char::from_u32(0x6000 + i as u32).unwrap();
        nodes.push(SnapshotNode {
            edge: ch.to_string(),
            tenants: vec![(format!("T_{i}"), (i + 1) as u64)],
            child_count: 0,
        });
    }
    let tree = Tree::from_snapshot(&TreeSnapshot { nodes });

    EVICT_ANCESTOR_PROBES.set(0);
    EVICT_CHILD_PROBES.set(0);
    tree.evict_tenant_by_size(n * unit);
    assert_eq!(EVICT_ANCESTOR_PROBES.get(), n);
    assert_eq!(EVICT_CHILD_PROBES.get(), 0);
    assert_eq!(tree.total_char_size(), n * unit);
    assert_eq!(tree.tenant_char_size(&u), n * unit);
    assert_eq!(reachable_chars(&tree, "U"), n * unit);
    for i in 0..n {
        let ti: TenantId = Arc::from(format!("T_{i}"));
        assert_eq!(tree.tenant_char_size(&ti), 0);
    }

    let sym = Tree::from_snapshot(&TreeSnapshot {
        nodes: vec![
            SnapshotNode {
                edge: String::new(),
                tenants: vec![
                    ("U".to_string(), 1),
                    ("T1".to_string(), 1),
                    ("T2".to_string(), 1),
                ],
                child_count: 2,
            },
            SnapshotNode {
                edge: "a".to_string(),
                tenants: vec![("T1".to_string(), 5_000), ("U".to_string(), 20_000)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "x".to_string(),
                tenants: vec![("T1".to_string(), 4_000)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "g".to_string(),
                tenants: vec![("U".to_string(), 20_000)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "l".to_string(),
                tenants: vec![("T2".to_string(), 1)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "b".to_string(),
                tenants: vec![("T2".to_string(), 5_000), ("U".to_string(), 20_000)],
                child_count: 2,
            },
            SnapshotNode {
                edge: "x".to_string(),
                tenants: vec![("T2".to_string(), 4_000)],
                child_count: 0,
            },
            SnapshotNode {
                edge: "g".to_string(),
                tenants: vec![("U".to_string(), 20_000)],
                child_count: 1,
            },
            SnapshotNode {
                edge: "l".to_string(),
                tenants: vec![("T1".to_string(), 2)],
                child_count: 0,
            },
        ],
    });
    EVICT_ANCESTOR_PROBES.set(0);
    EVICT_CHILD_PROBES.set(0);
    sym.evict_tenant_by_size(8 * unit);
    assert_eq!(EVICT_ANCESTOR_PROBES.get(), 2);
    assert_eq!(EVICT_CHILD_PROBES.get(), 0);
    assert_eq!(sym.tenant_char_size(&Arc::from("T1")), 2 * unit);
    assert_eq!(sym.tenant_char_size(&Arc::from("T2")), 2 * unit);
    assert_eq!(sym.tenant_char_size(&u), 4 * unit);
}

#[test]
fn test_evict_by_tenant_rescans_when_stale_pop_ancestor_was_dropped() {
    let t: TenantId = Arc::from("t1");
    let unit = 1 + NODE_WEIGHT;

    let overlap = Tree::new();
    overlap.insert_text("0", "t1");
    overlap.insert_text("p", "t1");
    overlap.insert_text("px", "t1");
    overlap.insert_text("q", "t1");
    let node_0 = Arc::clone(overlap.root.children.get(&'0').unwrap().value());
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_0_parent = node_0.parent.write();
        let sweep1 = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            overlap.evict_by_tenant(&t, unit);
        });
        wait_until_or_done(
            &done,
            || {
                !node_0.tenant_last_access_time.contains_key("t1")
                    && overlap.tenant_char_size(&t) == 3 * unit
            },
            "sweep1 did not debit node_0 before blocking on detach",
        );
        overlap.evict_by_tenant(&t, 2 * unit);
        assert!(overlap.root.children.contains_key(&'p'));
        drop(guard_0_parent);
        sweep1.join().unwrap();
    });
    assert!(!overlap.root.children.contains_key(&'p'));
    assert_eq!(overlap.prefix_match_tenant("q", "t1"), "q");
    assert_eq!(
        overlap.tenant_char_size(&t),
        reachable_chars(&overlap, "t1")
    );
    assert_tree_prefix_closed_and_non_empty(&overlap);

    let tree = Tree::new();
    tree.insert_text("0", "t1");
    tree.insert_text("g", "t1");
    tree.insert_text("gp", "t1");
    tree.insert_text("gpx", "t1");
    tree.insert_text("q", "t1");

    let node_0 = Arc::clone(tree.root.children.get(&'0').unwrap().value());
    let node_g = Arc::clone(tree.root.children.get(&'g').unwrap().value());
    let node_gp = Arc::clone(node_g.children.get(&'p').unwrap().value());
    let node_gpx = Arc::clone(node_gp.children.get(&'x').unwrap().value());

    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_gpx = node_gpx.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_by_tenant(&t, unit);
        });
        wait_until_cleared(&done, &node_0, "t1");
        assert!(node_gpx.tenant_last_access_time.remove("t1").is_some());
        assert!(node_gp.children.remove(&'x').is_some());
        assert!(node_gp.tenant_last_access_time.remove("t1").is_some());
        assert!(node_g.children.remove(&'p').is_some());
        tree.sub_tenant_chars(&t, 2 * unit);
        let gp_weak = Arc::downgrade(&node_gp);
        drop(node_gp);
        assert_eq!(gp_weak.strong_count(), 0);
        drop(guard_gpx);
        evictor.join().unwrap();
    });
    assert!(!tree.root.children.contains_key(&'g'));
    assert_eq!(tree.prefix_match_tenant("q", "t1"), "q");
    assert_eq!(tree.tenant_char_size(&t), reachable_chars(&tree, "t1"));
    assert_tree_prefix_closed_and_non_empty(&tree);
}

struct DecOnDrop<'a>(&'a AtomicUsize);
impl Drop for DecOnDrop<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

#[test]
fn test_evict_waits_for_active_merge_and_does_not_strand_graft() {
    let t: TenantId = Arc::from("T");
    let t_key = intern_tenant("T");
    let unit = 1 + NODE_WEIGHT;

    let local = Arc::new(Tree::new());
    local.insert_text("0", "T");
    local.insert_text("1", "U");
    local.insert_text("a", "T");
    let node_1 = Arc::clone(local.root.children.get(&'1').unwrap().value());
    let node_a = Arc::clone(local.root.children.get(&'a').unwrap().value());
    let ts_1 = *node_1.tenant_last_access_time.get("U").unwrap();
    let remote = Arc::new(Tree::new());
    remote.insert_text("1", "U");
    remote.insert_text("1z", "U");
    remote.insert_text("ab", "T");

    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_a = node_a.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            local.evict_by_tenant(&t, 0);
        });
        wait_until_or_done(
            &done,
            || !local.root.children.contains_key(&'0'),
            "evictor did not detach 0 before reaching a",
        );
        let gate_z = node_1.children.entry('z');
        let merger = scope.spawn(|| local.merge_tree(&remote));
        let parked = wait_until(|| {
            local.active_merges.load(Ordering::Acquire) == 1
                && *node_1.tenant_last_access_time.get("U").unwrap() > ts_1
        });
        assert!(parked, "merge_tree never parked on unrelated gate branch");
        drop(guard_a);
        wait_until_or_done(
            &done,
            || local.quiesce.merge_drain_lock.is_locked_exclusive(),
            "evictor did not wait for active merge before evicting a",
        );
        let still_owned = node_a.tenant_last_access_time.contains_key("T");
        let still_attached = local.root.children.contains_key(&'a');
        drop(gate_z);
        merger.join().unwrap();
        evictor.join().unwrap();
        assert!(still_owned);
        assert!(still_attached);
    });
    assert!(!local.root.children.contains_key(&'a'));
    assert_eq!(local.prefix_match_tenant("1z", "U"), "1z");
    assert_eq!(local.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&local, "T"), 0);
    assert_tree_prefix_closed_and_non_empty(&local);

    let gated = Tree::new();
    gated.insert_text("0", "T");
    gated.insert_text("a", "T");
    gated.insert_text("zz", "T");
    let g_a = Arc::clone(gated.root.children.get(&'a').unwrap().value());
    let g_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_a = g_a.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&g_done);
            gated.evict_tenant_by_size(2 * unit);
        });
        wait_until_or_done(
            &g_done,
            || !gated.root.children.contains_key(&'0'),
            "evictor did not detach 0 before reaching a",
        );
        gated.active_merges.fetch_add(1, Ordering::AcqRel);
        let active_guard = DecOnDrop(&gated.active_merges);
        drop(guard_a);
        wait_until_or_done(
            &g_done,
            || gated.quiesce.merge_drain_lock.is_locked_exclusive(),
            "evictor did not enter merge drain on a",
        );
        let child_b = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(NodeText::new("b".to_string())),
            tenant_last_access_time: new_tenant_map(),
            parent: RwLock::new(Some(Arc::downgrade(&g_a))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(&g_a) as usize),
            last_tenant: RwLock::new(Some(t_key.clone())),
            path_hash: AtomicU64::new(0),
        });
        child_b
            .tenant_last_access_time
            .insert(t_key.clone(), get_epoch());
        gated.add_tenant_chars(&t_key, unit);
        g_a.children.insert('b', child_b);
        drop(active_guard);
        evictor.join().unwrap();
    });
    assert_eq!(gated.prefix_match_tenant("ab", "T"), "ab");
    assert!(!gated.root.children.contains_key(&'z'));
    assert_eq!(gated.tenant_char_size(&t), 2 * unit);
    assert_tree_prefix_closed_and_non_empty(&gated);

    let non_empty = Tree::new();
    non_empty.insert_text("a", "T");
    let ne_a = Arc::clone(non_empty.root.children.get(&'a').unwrap().value());
    let ne_done = AtomicBool::new(false);
    thread::scope(|scope| {
        non_empty.active_merges.fetch_add(1, Ordering::AcqRel);
        let active_guard = DecOnDrop(&non_empty.active_merges);
        let detacher = scope.spawn(|| {
            let _flag = SetOnDrop(&ne_done);
            non_empty.detach_if_empty(&non_empty.root, 'a', &ne_a)
        });
        assert!(
            wait_until(|| ne_done.load(Ordering::Acquire)),
            "detach_if_empty drained for a non-empty node"
        );
        drop(active_guard);
        assert!(!detacher.join().unwrap());
    });

    for populate in [true, false] {
        let tree = Tree::new();
        tree.insert_text("a", "T");
        let n_a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        let removed = tree.remove_tenant_from_node(&n_a, &t);
        tree.sub_tenant_chars(&t, removed);
        assert!(n_a.is_empty());
        let d_done = AtomicBool::new(false);
        thread::scope(|scope| {
            tree.active_merges.fetch_add(1, Ordering::AcqRel);
            let active_guard = DecOnDrop(&tree.active_merges);
            let detacher = scope.spawn(|| {
                let _flag = SetOnDrop(&d_done);
                tree.detach_empty_ancestors(&n_a);
            });
            wait_until_or_done(
                &d_done,
                || tree.quiesce.merge_drain_lock.is_locked_exclusive(),
                "detacher did not enter merge drain",
            );
            let held = tree.root.children.contains_key(&'a') && !d_done.load(Ordering::Acquire);
            if populate {
                let child_b = Arc::new(Node {
                    children: new_children_map(),
                    text: RwLock::new(NodeText::new("b".to_string())),
                    tenant_last_access_time: new_tenant_map(),
                    parent: RwLock::new(Some(Arc::downgrade(&n_a))),
                    parent_ptr: AtomicUsize::new(Arc::as_ptr(&n_a) as usize),
                    last_tenant: RwLock::new(Some(t_key.clone())),
                    path_hash: AtomicU64::new(0),
                });
                child_b
                    .tenant_last_access_time
                    .insert(t_key.clone(), get_epoch());
                tree.add_tenant_chars(&t_key, unit);
                n_a.children.insert('b', child_b);
            }
            drop(active_guard);
            detacher.join().unwrap();
            assert!(held);
        });
        assert_eq!(tree.root.children.contains_key(&'a'), populate);
        if populate {
            assert_eq!(tree.tenant_char_size(&t), unit);
            assert_eq!(reachable_chars(&tree, "T"), unit);
        } else {
            assert_eq!(tree.total_char_size(), 0);
        }
    }

    let fair = Tree::new();
    fair.insert_text("a", "T");
    let remote_u = Tree::new();
    remote_u.insert_text("z", "U");
    let f_done = AtomicBool::new(false);
    let m2_done = AtomicBool::new(false);
    let m2_cloned = Arc::new(AtomicBool::new(false));
    thread::scope(|scope| {
        fair.active_merges.fetch_add(1, Ordering::AcqRel);
        let active_guard = DecOnDrop(&fair.active_merges);
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&f_done);
            fair.evict_by_tenant(&t, 0);
        });
        wait_until_or_done(
            &f_done,
            || fair.quiesce.merge_drain_lock.is_locked_exclusive(),
            "evictor did not publish merge drain waiter",
        );
        let flag = Arc::clone(&m2_cloned);
        let merge2 = scope.spawn(|| {
            let _flag = SetOnDrop(&m2_done);
            MERGE_AFTER_CLONE_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(move || flag.store(true, Ordering::Release)));
            });
            fair.merge_tree(&remote_u);
        });
        wait_until_or_done(
            &m2_done,
            || m2_cloned.load(Ordering::Acquire),
            "second merge did not reach enter_mutation",
        );
        for _ in 0..256 {
            thread::yield_now();
        }
        assert_eq!(fair.active_merges.load(Ordering::Acquire), 1);
        assert!(!m2_done.load(Ordering::Acquire));
        drop(active_guard);
        evictor.join().unwrap();
        merge2.join().unwrap();
    });
    assert_eq!(fair.tenant_char_size(&t), 0);
    assert_eq!(fair.prefix_match_tenant("z", "U"), "z");
    fair.insert_text("ok", "U");
    assert_eq!(fair.prefix_match_tenant("ok", "U"), "ok");
    assert_tree_prefix_closed_and_non_empty(&fair);

    let overlap = Tree::new();
    let r1 = Tree::new();
    r1.insert_text("u1", "U");
    let r2 = Tree::new();
    r2.insert_text("u2", "U");
    let stop_merges = AtomicBool::new(false);
    thread::scope(|scope| {
        let m1 = scope.spawn(|| {
            while !stop_merges.load(Ordering::Acquire) {
                overlap.merge_tree(&r1);
            }
        });
        let m2 = scope.spawn(|| {
            while !stop_merges.load(Ordering::Acquire) {
                overlap.merge_tree(&r2);
            }
        });
        {
            let _stop = SetOnDrop(&stop_merges);
            for i in 0..32usize {
                overlap.insert_text("a", "T");
                overlap.insert_text("ab", "T");
                match i % 3 {
                    0 => overlap.evict_by_tenant(&t, 0),
                    1 => overlap.evict_tenant_by_size(2 * (2 + NODE_WEIGHT)),
                    _ => overlap.remove_tenant_all(&t),
                }
            }
        }
        m1.join().unwrap();
        m2.join().unwrap();
    });
    assert_tree_prefix_closed_and_non_empty(&overlap);

    for round in 0..96usize {
        let local = Tree::new();
        local.insert_text("a", "T");
        let remote = Tree::new();
        remote.insert_text("a", "T");
        remote.insert_text("ab", "T");
        thread::scope(|scope| {
            scope.spawn(|| local.merge_tree(&remote));
            scope.spawn(|| match round % 2 {
                0 => local.evict_by_tenant(&t, 0),
                _ => local.evict_tenant_by_size(unit),
            });
        });
        assert_tree_prefix_closed_and_non_empty(&local);
    }
}

#[test]
fn test_evict_tenant_by_size_retries_linked_parent_across_split() {
    let t: TenantId = Arc::from("t1");
    let u: TenantId = Arc::from("u1");
    let t_key = intern_tenant("t1");
    let u_key = intern_tenant("u1");
    let unit = 1 + NODE_WEIGHT;

    let tree = Tree::new();
    tree.insert_text("0", "t1");
    tree.insert_text("ab", "t1");
    tree.insert_text("abc", "t1");
    tree.insert_text("", "u1");
    let node_0 = Arc::clone(tree.root.children.get(&'0').unwrap().value());
    let node_ab = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let node_c = Arc::clone(node_ab.children.get(&'c').unwrap().value());
    let ab_ts = *node_ab.tenant_last_access_time.get("t1").unwrap();

    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_c = node_c.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_tenant_by_size(unit);
        });
        wait_until_cleared(&done, &node_0, "t1");
        let Entry::Occupied(mut entry) = tree.root.children.entry('a') else {
            panic!("expected 'a' edge");
        };
        drop(guard_c);
        wait_until_or_done(
            &done,
            || node_ab.children.is_empty() && Arc::strong_count(&tree.root) >= 2,
            "evictor never blocked in linked_parent on root entry",
        );
        let split_node = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(NodeText::new("a".to_string())),
            tenant_last_access_time: new_tenant_map(),
            parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
            last_tenant: RwLock::new(Some(u_key.clone())),
            path_hash: AtomicU64::new(0),
        });
        split_node
            .tenant_last_access_time
            .insert(t_key.clone(), ab_ts);
        split_node
            .tenant_last_access_time
            .insert(u_key.clone(), get_epoch());
        split_node.children.insert('b', Arc::clone(&node_ab));
        let mut ab_text = node_ab.text.write();
        *node_ab.parent.write() = Some(Arc::downgrade(&split_node));
        node_ab
            .parent_ptr
            .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
        *ab_text = NodeText::new("b".to_string());
        drop(ab_text);
        tree.add_tenant_chars(&t_key, NODE_WEIGHT);
        tree.add_tenant_chars(&u_key, unit);
        entry.insert(split_node);
        drop(entry);
        evictor.join().unwrap();
    });
    assert_eq!(tree.total_char_size(), unit);
    assert_eq!(tree.tenant_char_size(&t), 0);
    assert_eq!(tree.tenant_char_size(&u), unit);
    assert_eq!(
        <Tree as RadixTree>::prefix_match(&tree, "a").as_deref(),
        Some("u1")
    );
    assert_tree_prefix_closed_and_non_empty(&tree);

    let direct = Tree::new();
    direct.insert_text("ab", "t1");
    let d_ab = Arc::clone(direct.root.children.get(&'a').unwrap().value());
    let split = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("a".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&direct.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&direct.root) as usize),
        last_tenant: RwLock::new(Some(t_key.clone())),
        path_hash: AtomicU64::new(0),
    });
    split
        .tenant_last_access_time
        .insert(t_key.clone(), get_epoch());
    let r_done = AtomicBool::new(false);
    let res = thread::scope(|scope| {
        let Entry::Occupied(mut entry) = direct.root.children.entry('a') else {
            panic!("expected 'a' edge");
        };
        let reader = scope.spawn(|| {
            let _flag = SetOnDrop(&r_done);
            Tree::with_live_edge(&d_ab, || {})
        });
        wait_until_or_done(
            &r_done,
            || Arc::strong_count(&direct.root) >= 2,
            "reader never blocked in linked_parent on root entry",
        );
        split.children.insert('b', Arc::clone(&d_ab));
        let mut text = d_ab.text.write();
        *d_ab.parent.write() = Some(Arc::downgrade(&split));
        d_ab.parent_ptr
            .store(Arc::as_ptr(&split) as usize, Ordering::Release);
        *text = NodeText::new("b".to_string());
        drop(text);
        entry.insert(Arc::clone(&split));
        drop(entry);
        reader.join().unwrap()
    });
    let (linked, parent) = res.expect("linked_parent must succeed after split");
    assert!(linked);
    assert!(Arc::ptr_eq(&parent, &split));
}

#[test]
fn test_evict_by_tenant_drains_remaining_heap_after_final_pass_dropped_parent() {
    let t: TenantId = Arc::from("t1");
    let t_key = intern_tenant("t1");
    let t2_key = intern_tenant("t2");
    let unit = 1 + NODE_WEIGHT;
    let tree = Tree::new();
    let pairs = [('0', 'a'), ('1', 'b'), ('2', 'c'), ('3', 'd')];
    for &(gate, ch) in &pairs {
        tree.insert_text(&gate.to_string(), "t1");
        tree.insert_text(&ch.to_string(), "t1");
        tree.insert_text(&format!("{ch}x"), "t1");
    }
    tree.insert_text("q", "t1");

    let mut staged = Vec::new();
    let mut children = Vec::new();
    for &(gate, ch) in &pairs {
        let n_gate = Arc::clone(tree.root.children.get(&gate).unwrap().value());
        let n_parent = Arc::clone(tree.root.children.get(&ch).unwrap().value());
        let n_child = Arc::clone(n_parent.children.get(&'x').unwrap().value());
        staged.push((ch, n_gate, n_parent));
        children.push(n_child);
    }

    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let mut guards: Vec<_> = children.iter().map(|c| Some(c.text.write())).collect();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_by_tenant(&t, 0);
        });
        for (idx, (ch, n_gate, n_parent)) in staged.into_iter().enumerate() {
            wait_until_cleared(&done, &n_gate, "t1");
            assert!(children[idx].tenant_last_access_time.remove("t1").is_some());
            assert!(n_parent.children.remove(&'x').is_some());
            assert!(n_parent.tenant_last_access_time.remove("t1").is_some());
            assert!(tree.root.children.remove(&ch).is_some());
            tree.sub_tenant_chars(&t, 2 * unit);
            let weak_parent = Arc::downgrade(&n_parent);
            drop(n_parent);
            assert_eq!(weak_parent.strong_count(), 0);
            guards[idx].take();
        }
        evictor.join().unwrap();
    });
    assert!(tree.root.children.is_empty());
    assert_eq!(tree.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&tree, "t1"), 0);
    assert_tree_prefix_closed_and_non_empty(&tree);

    let gp_tree = Tree::new();
    for &(gate, ch) in &[('0', 'a'), ('1', 'b'), ('2', 'c')] {
        gp_tree.insert_text(&gate.to_string(), "t1");
        gp_tree.insert_text(&ch.to_string(), "t1");
        gp_tree.insert_text(&format!("{ch}x"), "t1");
    }
    gp_tree.insert_text("3", "t1");
    gp_tree.insert_text("d", "t1");
    gp_tree.insert_text("dx", "t1");
    gp_tree.insert_text("dxy", "t1");
    let mut gp_staged = Vec::new();
    let mut gp_leaves = Vec::new();
    for &(gate, ch) in &[('0', 'a'), ('1', 'b'), ('2', 'c')] {
        let n_gate = Arc::clone(gp_tree.root.children.get(&gate).unwrap().value());
        let n_parent = Arc::clone(gp_tree.root.children.get(&ch).unwrap().value());
        let n_child = Arc::clone(n_parent.children.get(&'x').unwrap().value());
        gp_staged.push((ch, n_gate, n_parent));
        gp_leaves.push(n_child);
    }
    let n_gate_3 = Arc::clone(gp_tree.root.children.get(&'3').unwrap().value());
    let n_d = Arc::clone(gp_tree.root.children.get(&'d').unwrap().value());
    let n_dx = Arc::clone(n_d.children.get(&'x').unwrap().value());
    let n_dxy = Arc::clone(n_dx.children.get(&'y').unwrap().value());
    gp_leaves.push(Arc::clone(&n_dxy));

    let gp_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let mut guards: Vec<_> = gp_leaves.iter().map(|c| Some(c.text.write())).collect();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&gp_done);
            gp_tree.evict_by_tenant(&t, 0);
        });
        for (idx, (ch, n_gate, n_parent)) in gp_staged.into_iter().enumerate() {
            wait_until_cleared(&gp_done, &n_gate, "t1");
            assert!(gp_leaves[idx]
                .tenant_last_access_time
                .remove("t1")
                .is_some());
            assert!(n_parent.children.remove(&'x').is_some());
            assert!(n_parent.tenant_last_access_time.remove("t1").is_some());
            assert!(gp_tree.root.children.remove(&ch).is_some());
            gp_tree.sub_tenant_chars(&t, 2 * unit);
            let weak_parent = Arc::downgrade(&n_parent);
            drop(n_parent);
            assert_eq!(weak_parent.strong_count(), 0);
            guards[idx].take();
        }
        wait_until_cleared(&gp_done, &n_gate_3, "t1");
        assert!(n_dxy.tenant_last_access_time.remove("t1").is_some());
        assert!(n_dx.children.remove(&'y').is_some());
        assert!(n_dx.tenant_last_access_time.remove("t1").is_some());
        assert!(n_d.children.remove(&'x').is_some());
        gp_tree.sub_tenant_chars(&t, 2 * unit);
        let weak_dx = Arc::downgrade(&n_dx);
        drop(n_dx);
        assert_eq!(weak_dx.strong_count(), 0);
        guards[3].take();
        evictor.join().unwrap();
    });
    assert!(gp_tree.root.children.is_empty());
    assert_eq!(gp_tree.tenant_char_size(&t), 0);
    assert_eq!(reachable_chars(&gp_tree, "t1"), 0);
    assert_tree_prefix_closed_and_non_empty(&gp_tree);

    let split_drop = Tree::new();
    split_drop.insert_text("0", "t1");
    split_drop.insert_text("abc", "t1");
    split_drop.insert_text("q", "t1");
    split_drop.insert_text("", "t2");
    let sd_0 = Arc::clone(split_drop.root.children.get(&'0').unwrap().value());
    let sd_abc = Arc::clone(split_drop.root.children.get(&'a').unwrap().value());
    let abc_ts = *sd_abc.tenant_last_access_time.get("t1").unwrap();
    let split_a = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("a".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&split_drop.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&split_drop.root) as usize),
        last_tenant: RwLock::new(Some(t2_key.clone())),
        path_hash: AtomicU64::new(0),
    });
    split_a
        .tenant_last_access_time
        .insert(t_key.clone(), abc_ts);
    split_a
        .tenant_last_access_time
        .insert(t2_key.clone(), get_epoch());
    let split_b = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("b".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&split_a))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&split_a) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    let sd_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let mut guard_abc = sd_abc.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&sd_done);
            split_drop.evict_by_tenant(&t, unit);
        });
        wait_until_cleared(&sd_done, &sd_0, "t1");
        *sd_abc.parent.write() = Some(Arc::downgrade(&split_b));
        sd_abc
            .parent_ptr
            .store(Arc::as_ptr(&split_b) as usize, Ordering::Release);
        *guard_abc = NodeText::new("c".to_string());
        assert!(sd_abc.tenant_last_access_time.remove("t1").is_some());
        split_drop.sub_tenant_chars(&t, 2);
        split_drop.add_tenant_chars(&t2_key, unit);
        split_drop.root.children.insert('a', Arc::clone(&split_a));
        let weak_b = Arc::downgrade(&split_b);
        drop(split_b);
        assert_eq!(weak_b.strong_count(), 0);
        drop(guard_abc);
        evictor.join().unwrap();
    });
    assert!(!split_a.tenant_last_access_time.contains_key("t1"));
    assert_eq!(split_drop.prefix_match_tenant("q", "t1"), "q");
    assert_eq!(split_drop.tenant_char_size(&t), unit);
    assert_tree_prefix_closed_and_non_empty(&split_drop);

    let lp_none = Tree::new();
    lp_none.insert_text("0", "t1");
    lp_none.insert_text("g", "t1");
    lp_none.insert_text("gp", "t1");
    lp_none.insert_text("gpx", "t1");
    lp_none.insert_text("gpxy", "t1");
    lp_none.insert_text("q", "t1");
    let ln_0 = Arc::clone(lp_none.root.children.get(&'0').unwrap().value());
    let ln_g = Arc::clone(lp_none.root.children.get(&'g').unwrap().value());
    let ln_gp = Arc::clone(ln_g.children.get(&'p').unwrap().value());
    let ln_gpx = Arc::clone(ln_gp.children.get(&'x').unwrap().value());
    let ln_gpxy = Arc::clone(ln_gpx.children.get(&'y').unwrap().value());
    ln_gpx
        .tenant_last_access_time
        .insert(t2_key.clone(), get_epoch());
    let ln_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_y = ln_gpxy.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&ln_done);
            lp_none.evict_by_tenant(&t, unit);
        });
        wait_until_cleared(&ln_done, &ln_0, "t1");
        assert!(ln_gpx.tenant_last_access_time.remove("t1").is_some());
        assert!(ln_gp.children.remove(&'x').is_some());
        assert!(ln_gp.tenant_last_access_time.remove("t1").is_some());
        assert!(ln_g.children.remove(&'p').is_some());
        lp_none.sub_tenant_chars(&t, 2 * unit);
        let weak_gp = Arc::downgrade(&ln_gp);
        drop(ln_gp);
        assert_eq!(weak_gp.strong_count(), 0);
        drop(guard_y);
        evictor.join().unwrap();
    });
    assert!(!lp_none.root.children.contains_key(&'g'));
    assert_eq!(lp_none.prefix_match_tenant("q", "t1"), "q");
    assert_eq!(lp_none.tenant_char_size(&t), unit);
    assert_eq!(
        lp_none.tenant_char_size(&t),
        reachable_chars(&lp_none, "t1")
    );
}

#[test]
fn test_evict_scan_reuses_sampled_child_ownership_when_leaf_stripped_mid_scan() {
    let t: TenantId = Arc::from("T");
    for tree_wide in [false, true] {
        let tree = Tree::new();
        for p in ["a", "ab", "abc", "abcd", "abcde"] {
            tree.insert_text(p, "T");
        }
        let node_a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        let node_b = Arc::clone(node_a.children.get(&'b').unwrap().value());
        let node_c = Arc::clone(node_b.children.get(&'c').unwrap().value());
        let node_d = Arc::clone(node_c.children.get(&'d').unwrap().value());
        let node_e = Arc::clone(node_d.children.get(&'e').unwrap().value());
        let base_weak = Arc::weak_count(&node_e);
        let done = AtomicBool::new(false);
        thread::scope(|scope| {
            let gate_e = node_e.children.entry('z');
            let evictor = scope.spawn(|| {
                let _flag = SetOnDrop(&done);
                if tree_wide {
                    tree.evict_tenant_by_size(0);
                } else {
                    tree.evict_by_tenant(&t, 0);
                }
            });
            wait_until_or_done(
                &done,
                || Arc::weak_count(&node_e) >= base_weak + 2,
                "scan did not sample abcde as witness before visiting it",
            );
            let removed = tree.remove_tenant_from_node(&node_e, &t);
            tree.sub_tenant_chars(&t, removed);
            drop(gate_e);
            evictor.join().unwrap();
        });
        assert_eq!(tree.tenant_char_size(&t), 0);
        assert_eq!(tree.total_char_size(), 0);
        assert!(tree.root.children.is_empty());
        assert_tree_prefix_closed_and_non_empty(&tree);
    }

    let direct = Tree::new();
    for p in ["a", "ab", "abc", "abcd", "abcde"] {
        direct.insert_text(p, "T");
    }
    let node_e = path_nodes(&direct, "abcde").pop().unwrap();
    let base_weak = Arc::weak_count(&node_e);
    let done = AtomicBool::new(false);
    let pq_len = thread::scope(|scope| {
        let gate_e = node_e.children.entry('z');
        let scanner = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            direct.scan_eviction(Some(&t)).0.len()
        });
        wait_until_or_done(
            &done,
            || Arc::weak_count(&node_e) >= base_weak + 2,
            "direct scan did not reach abcde",
        );
        let removed = direct.remove_tenant_from_node(&node_e, &t);
        direct.sub_tenant_chars(&t, removed);
        drop(gate_e);
        scanner.join().unwrap()
    });
    assert_eq!(pq_len, 1);
}

#[test]
fn test_evict_tenant_by_size_follows_unscanned_split_parent_above_scanned_nodes() {
    let t: TenantId = Arc::from("T");

    let tree = Tree::new();
    tree.insert_text("0", "T");
    tree.insert_text("ab", "T");
    tree.insert_text("abc", "T");
    tree.insert_text("ab", "U");
    let node_ab = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let node_c = Arc::clone(node_ab.children.get(&'c').unwrap().value());
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_c = node_c.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            tree.evict_tenant_by_size(0);
        });
        wait_until_or_done(
            &done,
            || !tree.root.children.contains_key(&'0'),
            "evictor did not detach 0 before reaching c",
        );
        tree.insert_text("a", "U");
        let removed = tree.remove_tenant_from_node(&node_ab, &t);
        tree.sub_tenant_chars(&t, removed);
        drop(guard_c);
        evictor.join().unwrap();
    });
    assert_eq!(tree.total_char_size(), 0);
    assert_eq!(tree.tenant_char_size(&t), 0);
    assert!(tree.root.children.is_empty());
    assert_tree_prefix_closed_and_non_empty(&tree);

    let deep = Tree::new();
    deep.insert_text("0", "T");
    deep.insert_text("xy", "T");
    deep.insert_text("xyz", "T");
    deep.insert_text("xyzw", "T");
    deep.insert_text("xy", "U");
    deep.insert_text("xyz", "U");
    let node_xy = Arc::clone(deep.root.children.get(&'x').unwrap().value());
    let node_z = Arc::clone(node_xy.children.get(&'z').unwrap().value());
    let node_w = Arc::clone(node_z.children.get(&'w').unwrap().value());
    let d_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_w = node_w.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&d_done);
            deep.evict_tenant_by_size(0);
        });
        wait_until_or_done(
            &d_done,
            || !deep.root.children.contains_key(&'0'),
            "evictor did not detach 0 before reaching w",
        );
        deep.insert_text("x", "U");
        let rem_z = deep.remove_tenant_from_node(&node_z, &t);
        let rem_y = deep.remove_tenant_from_node(&node_xy, &t);
        deep.sub_tenant_chars(&t, rem_z + rem_y);
        drop(guard_w);
        evictor.join().unwrap();
    });
    assert_eq!(deep.total_char_size(), 0);
    assert_eq!(deep.tenant_char_size(&t), 0);
    assert!(deep.root.children.is_empty());
    assert_tree_prefix_closed_and_non_empty(&deep);
}

#[test]
fn test_evict_preserves_hash_publication_for_surviving_tenant_without_resurrection() {
    let t: TenantId = Arc::from("T");
    let t_key = intern_tenant("T");
    let h = 0x51a9_4001u64;

    for use_fused in [false, true] {
        let tree = Tree::new();
        tree.insert_text("a", "U");
        let node_a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
        let ins_done = AtomicBool::new(false);
        let base_weak = Arc::weak_count(&node_a);
        thread::scope(|scope| {
            let hash_guard = tree.hashed.entry(h);
            let inserter = scope.spawn(|| {
                let _flag = SetOnDrop(&ins_done);
                if use_fused {
                    tree.match_and_insert_with_hash("a", Some(h), |_| Some("T"));
                } else {
                    tree.insert_text_with_hash("a", "T", h);
                }
            });
            wait_until_or_done(
                &ins_done,
                || {
                    Arc::weak_count(&node_a) > base_weak
                        && matches!(
                            node_a.tenant_last_access_time.try_get("T"),
                            dashmap::try_result::TryResult::Locked
                        )
                },
                "inserter did not reach hash publication",
            );
            let evictor = scope.spawn(|| tree.evict_by_tenant(&t, 0));
            drop(hash_guard);
            inserter.join().unwrap();
            evictor.join().unwrap();
        });
        assert!(!node_a.tenant_last_access_time.contains_key("T"));
        assert_eq!(tree.tenant_char_size(&t), 0);
        assert_eq!(tree.hashed_paths(), 1);
        assert!(tree.insert_tenant_by_hash(h, "V"));
        assert_eq!(tree.prefix_match_tenant("a", "V"), "a");
        assert_tree_prefix_closed_and_non_empty(&tree);
    }

    let fused_post_evict = Tree::new();
    fused_post_evict.insert_text("a", "U");
    let fa = Arc::clone(fused_post_evict.root.children.get(&'a').unwrap().value());
    fused_post_evict.stamp_or_record(&fa, &t_key, get_epoch(), Naming::Newest(0x51a9_4002));
    assert!(!fa.tenant_last_access_time.contains_key("T"));
    assert_eq!(fused_post_evict.tenant_char_size(&t), 0);
    assert!(fused_post_evict.insert_tenant_by_hash(0x51a9_4002, "V"));
    assert_eq!(fused_post_evict.prefix_match_tenant("a", "V"), "a");

    let split_survive = Tree::new();
    split_survive.insert_text("ab", "U");
    let sb = Arc::clone(split_survive.root.children.get(&'a').unwrap().value());
    split_survive.insert_text("a", "U");
    split_survive.stamp_or_record(&sb, &t_key, get_epoch(), Naming::Newest(0x51a9_4003));
    assert!(!sb.tenant_last_access_time.contains_key("T"));
    assert!(split_survive.insert_tenant_by_hash(0x51a9_4003, "V"));
    assert_eq!(split_survive.prefix_match_tenant("ab", "V"), "ab");

    let race = Tree::new();
    race.insert_text("a", "U");
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let _stop = SetOnDrop(&done);
            for i in 0..200u64 {
                let hash = 0x7000 + i;
                if i % 2 == 0 {
                    race.insert_text_with_hash("a", "T", hash);
                } else {
                    race.match_and_insert_with_hash("a", Some(hash), |_| Some("T"));
                }
                assert!(
                    race.insert_tenant_by_hash(hash, "V"),
                    "hash {hash:#x} missing on surviving a/U"
                );
            }
        });
        let evictor = scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                race.evict_by_tenant(&t, 0);
            }
        });
        writer.join().unwrap();
        evictor.join().unwrap();
    });
    assert_tree_prefix_closed_and_non_empty(&race);
}

#[test]
fn test_evict_caches_fallback_witness_after_split_invalidates_last_witness() {
    let t: TenantId = Arc::from("T");
    let n = 256usize;
    let unit = 1 + NODE_WEIGHT;

    let tree = Tree::new();
    tree.insert_text("0", "T");
    let mut leaves = Vec::with_capacity(n);
    for i in 0..n {
        let ch = char::from_u32(0x4E00 + i as u32).unwrap();
        let path = format!("p{ch}");
        tree.insert_text(&path, "U");
        tree.insert_text(&path, "T");
        leaves.push(ch);
    }
    let split_ch = ('a'..='z')
        .find(|&cand| {
            let probe = Tree::new();
            for &ch in &leaves {
                probe.insert_text(&format!("p{ch}"), "U");
            }
            probe.insert_text(&format!("p{cand}y"), "T");
            let p = probe.root.children.get(&'p').unwrap();
            let late = p
                .children
                .iter()
                .position(|e| *e.key() == cand)
                .is_some_and(|pos| pos >= n / 2);
            late
        })
        .expect("found late-iterating split char");
    let split_full = format!("p{split_ch}y");
    let split_prefix = format!("p{split_ch}");
    tree.insert_text(&split_full, "T");
    let node_p = Arc::clone(tree.root.children.get(&'p').unwrap().value());
    let first_leaf = Arc::clone(node_p.children.get(&leaves[0]).unwrap().value());
    let done = AtomicBool::new(false);
    let probes = thread::scope(|scope| {
        let guard_leaf0 = first_leaf.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&done);
            EVICT_CHILD_PROBES.set(0);
            tree.evict_by_tenant(&t, 2 * unit);
            EVICT_CHILD_PROBES.get()
        });
        wait_until_or_done(
            &done,
            || !tree.root.children.contains_key(&'0'),
            "evictor did not detach 0 before reaching first stale leaf",
        );
        assert!(first_leaf.tenant_last_access_time.remove("T").is_some());
        let mut stripped = guard_leaf0.char_count() + NODE_WEIGHT;
        for &ch in &leaves[1..] {
            let leaf = Arc::clone(node_p.children.get(&ch).unwrap().value());
            stripped += tree.remove_tenant_from_node(&leaf, &t);
        }
        tree.sub_tenant_chars(&t, stripped);
        tree.insert_text(&split_prefix, "U");
        drop(guard_leaf0);
        evictor.join().unwrap()
    });
    assert!(
        probes <= n + 2,
        "split-invalidated witness fallback must cache replacement witness (probes={probes}, n={n})"
    );
    assert_eq!(tree.tenant_char_size(&t), 2 * unit);
    assert_eq!(tree.prefix_match_tenant(&split_full, "T"), split_prefix);
    assert_tree_prefix_closed_and_non_empty(&tree);
}

#[test]
fn test_detach_empty_root_returns_root_and_dropped_parent_returns_err() {
    let t: TenantId = Arc::from("T");
    let tree = Tree::new();
    tree.insert_text("a", "T");
    let node_a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    tree.remove_tenant_from_node(&tree.root, &t);
    let rem = tree.remove_tenant_from_node(&node_a, &t);
    tree.sub_tenant_chars(&t, rem);
    let survivor = tree.detach_empty_ancestors(&node_a);
    assert!(
        survivor.is_some_and(|n| Arc::ptr_eq(&n, &tree.root)),
        "detach_empty_ancestors must stop at root even when root is empty"
    );
    assert!(tree.root.children.is_empty());

    let orphan_tree = Tree::new();
    let dropped_parent = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("p".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&orphan_tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&orphan_tree.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    let child = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("c".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&dropped_parent))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&dropped_parent) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    drop(dropped_parent);
    let mut state = EvictionState::default();
    assert!(
        orphan_tree
            .find_owning_ancestor(Some(child), None, &t, &mut state)
            .is_err(),
        "find_owning_ancestor must return Err(()) when live parent weak link was dropped"
    );
}

#[test]
fn test_evict_tenant_by_size_rescans_after_split_and_dropped_parent() {
    let t: TenantId = Arc::from("T");
    let u: TenantId = Arc::from("U");
    let unit = 1 + NODE_WEIGHT;

    let split_only = Tree::new();
    split_only.insert_text("0", "T");
    split_only.insert_text("ab", "T");
    split_only.insert_text("abc", "T");
    let s_ab = Arc::clone(split_only.root.children.get(&'a').unwrap().value());
    let s_c = Arc::clone(s_ab.children.get(&'c').unwrap().value());
    let s_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_c = s_c.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&s_done);
            split_only.evict_tenant_by_size(0);
        });
        wait_until_or_done(
            &s_done,
            || !split_only.root.children.contains_key(&'0'),
            "evictor did not detach 0 before reaching c",
        );
        split_only.insert_text("a", "U");
        drop(guard_c);
        evictor.join().unwrap();
    });
    assert_eq!(split_only.total_char_size(), 0);
    assert_eq!(split_only.tenant_char_size(&t), 0);
    assert_eq!(split_only.tenant_char_size(&u), 0);
    assert!(split_only.root.children.is_empty());
    assert_tree_prefix_closed_and_non_empty(&split_only);

    let split_detach = Tree::new();
    split_detach.insert_text("0", "T");
    split_detach.insert_text("ab", "T");
    split_detach.insert_text("abc", "T");
    let d_ab = Arc::clone(split_detach.root.children.get(&'a').unwrap().value());
    let d_c = Arc::clone(d_ab.children.get(&'c').unwrap().value());
    let d_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_c = d_c.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&d_done);
            split_detach.evict_tenant_by_size(0);
        });
        wait_until_or_done(
            &d_done,
            || !split_detach.root.children.contains_key(&'0'),
            "evictor did not detach 0 before reaching c",
        );
        split_detach.insert_text("a", "U");
        let node_a = Arc::clone(split_detach.root.children.get(&'a').unwrap().value());
        let rem_b = split_detach.remove_tenant_from_node(&d_ab, &t);
        split_detach.sub_tenant_chars(&t, rem_b);
        assert!(d_ab.children.remove(&'c').is_some());
        assert!(node_a.children.remove(&'b').is_some());
        let weak_b = Arc::downgrade(&d_ab);
        drop(d_ab);
        assert_eq!(weak_b.strong_count(), 0);
        drop(guard_c);
        evictor.join().unwrap();
    });
    assert_eq!(split_detach.total_char_size(), 0);
    assert_eq!(split_detach.tenant_char_size(&t), 0);
    assert_eq!(split_detach.tenant_char_size(&u), 0);
    assert!(split_detach.root.children.is_empty());
    assert_tree_prefix_closed_and_non_empty(&split_detach);

    let err_rescan = Tree::new();
    err_rescan.insert_text("0", "T");
    err_rescan.insert_text("ab", "T");
    err_rescan.insert_text("abc", "T");
    err_rescan.insert_text("q", "T");
    let e_ab = Arc::clone(err_rescan.root.children.get(&'a').unwrap().value());
    let e_c = Arc::clone(e_ab.children.get(&'c').unwrap().value());
    let e_done = AtomicBool::new(false);
    thread::scope(|scope| {
        let guard_c = e_c.text.write();
        let evictor = scope.spawn(|| {
            let _flag = SetOnDrop(&e_done);
            err_rescan.evict_tenant_by_size(unit);
        });
        wait_until_or_done(
            &e_done,
            || !err_rescan.root.children.contains_key(&'0'),
            "evictor did not detach 0 before reaching c",
        );
        err_rescan.insert_text("a", "U");
        let node_a = Arc::clone(err_rescan.root.children.get(&'a').unwrap().value());
        let rem_u = err_rescan.remove_tenant_from_node(&node_a, &u);
        err_rescan.sub_tenant_chars(&u, rem_u);
        let rem_b = err_rescan.remove_tenant_from_node(&e_ab, &t);
        err_rescan.sub_tenant_chars(&t, rem_b);
        assert!(e_ab.children.remove(&'c').is_some());
        assert!(node_a.children.remove(&'b').is_some());
        let weak_b = Arc::downgrade(&e_ab);
        drop(e_ab);
        assert_eq!(weak_b.strong_count(), 0);
        drop(guard_c);
        evictor.join().unwrap();
    });
    assert!(!err_rescan.root.children.contains_key(&'a'));
    assert_eq!(err_rescan.prefix_match_tenant("q", "T"), "q");
    assert_eq!(err_rescan.total_char_size(), unit);
    assert_eq!(err_rescan.tenant_char_size(&t), unit);
    assert_tree_prefix_closed_and_non_empty(&err_rescan);
}

#[test]
fn test_find_owning_ancestor_dropped_witness_forces_rescan() {
    let t: TenantId = Arc::from("T");
    let u: TenantId = Arc::from("U");
    let unit = 1 + NODE_WEIGHT;

    let tree = Tree::new();
    tree.insert_text("a", "U");
    tree.insert_text("ag", "U");
    tree.insert_text("w", "T");
    let node_a = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let node_g = Arc::clone(node_a.children.get(&'g').unwrap().value());
    let node_w2 = Arc::clone(tree.root.children.get(&'w').unwrap().value());

    let dropped_w1 = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("d".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    let weak_w1 = Arc::downgrade(&dropped_w1);
    drop(dropped_w1);
    assert_eq!(weak_w1.strong_count(), 0);

    let mut state = EvictionState::default();
    state
        .scanned
        .insert(Arc::as_ptr(&node_a) as usize, Arc::downgrade(&node_a));
    assert!(
        tree.find_owning_ancestor(
            Some(Arc::clone(&node_g)),
            Some(weak_w1.clone()),
            &t,
            &mut state,
        )
        .is_err(),
        "dropped witnessed ancestor must return Err(()) when no higher ancestor is found"
    );

    let mut state_cur_none = EvictionState::default();
    assert!(
        tree.find_owning_ancestor(None, Some(weak_w1.clone()), &t, &mut state_cur_none)
            .is_err(),
        "lost must remain true across consecutive dropped links"
    );

    let dropped_mid = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("m".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    let live_witness = Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new("x".to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(&dropped_mid))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(&dropped_mid) as usize),
        last_tenant: RwLock::new(None),
        path_hash: AtomicU64::new(0),
    });
    drop(dropped_mid);

    let mut state_live = EvictionState::default();
    state_live
        .scanned
        .insert(Arc::as_ptr(&node_a) as usize, Arc::downgrade(&node_a));
    assert!(
        tree.find_owning_ancestor(
            Some(Arc::clone(&node_g)),
            Some(Arc::downgrade(&live_witness)),
            &t,
            &mut state_live,
        )
        .is_err(),
        "with_live_edge None on a witnessed ancestor (prev.is_some()) must return Err(())"
    );

    let mut state_higher = EvictionState::default();
    state_higher
        .scanned
        .insert(Arc::as_ptr(&node_a) as usize, Arc::downgrade(&node_a));
    state_higher
        .scanned
        .insert(Arc::as_ptr(&node_w2) as usize, Arc::downgrade(&node_w2));
    state_higher.nearest.insert(
        (Arc::clone(&t), weak_w1.as_ptr() as usize),
        Arc::downgrade(&node_w2),
    );
    let hit = tree
        .find_owning_ancestor(
            Some(Arc::clone(&node_g)),
            Some(weak_w1.clone()),
            &t,
            &mut state_higher,
        )
        .expect("higher scanned owning ancestor avoids rescan")
        .expect("expected higher scanned ancestor");
    assert!(Arc::ptr_eq(&hit.0, &node_w2));

    for drop_witness in [true, false] {
        let e2e = Tree::new();
        e2e.insert_text("0", "T");
        e2e.insert_text("ab", "T");
        e2e.insert_text("abg", "T");
        e2e.insert_text("abgh", "T");
        e2e.insert_text("abghl", "T");
        e2e.insert_text("abx", "T");
        e2e.insert_text("abgh", "U");
        let node_ab = Arc::clone(e2e.root.children.get(&'a').unwrap().value());
        let node_g = Arc::clone(node_ab.children.get(&'g').unwrap().value());
        let node_h = Arc::clone(node_g.children.get(&'h').unwrap().value());
        let node_l = Arc::clone(node_h.children.get(&'l').unwrap().value());
        let node_x = Arc::clone(node_ab.children.get(&'x').unwrap().value());
        let rem_g = e2e.remove_tenant_from_node(&node_g, &t);
        let rem_h = e2e.remove_tenant_from_node(&node_h, &t);
        e2e.sub_tenant_chars(&t, rem_g + rem_h);
        e2e.insert_text("q", "T");

        let done = AtomicBool::new(false);
        let _keep_g = Arc::clone(&node_g);
        let mut _keep_b = None;
        let node_a = thread::scope(|scope| {
            let guard_l = node_l.text.write();
            let evictor = scope.spawn(|| {
                let _flag = SetOnDrop(&done);
                e2e.evict_by_tenant(&t, unit);
            });
            wait_until_or_done(
                &done,
                || !e2e.root.children.contains_key(&'0'),
                "evictor did not detach 0 before reaching l",
            );
            e2e.insert_text("a", "U");
            let node_a = Arc::clone(e2e.root.children.get(&'a').unwrap().value());
            let rem_x = e2e.remove_tenant_from_node(&node_x, &t);
            let rem_b = e2e.remove_tenant_from_node(&node_ab, &t);
            e2e.sub_tenant_chars(&t, rem_x + rem_b);
            e2e.sub_tenant_chars(&u, 3 * unit);
            assert!(node_ab.children.remove(&'x').is_some());
            assert!(node_a.children.remove(&'b').is_some());
            if drop_witness {
                assert!(node_ab.children.remove(&'g').is_some());
                let weak_b = Arc::downgrade(&node_ab);
                drop(node_ab);
                assert_eq!(weak_b.strong_count(), 0);
            } else {
                let mid = Arc::new(Node {
                    children: new_children_map(),
                    text: RwLock::new(NodeText::new("m".to_string())),
                    tenant_last_access_time: new_tenant_map(),
                    parent: RwLock::new(Some(Arc::downgrade(&node_a))),
                    parent_ptr: AtomicUsize::new(Arc::as_ptr(&node_a) as usize),
                    last_tenant: RwLock::new(None),
                    path_hash: AtomicU64::new(0),
                });
                *node_ab.parent.write() = Some(Arc::downgrade(&mid));
                node_ab
                    .parent_ptr
                    .store(Arc::as_ptr(&mid) as usize, Ordering::Release);
                drop(mid);
                _keep_b = Some(node_ab);
            }
            drop(guard_l);
            evictor.join().unwrap();
            node_a
        });
        assert!(!node_a.tenant_last_access_time.contains_key("T"));
        assert_eq!(e2e.prefix_match_tenant("q", "T"), "q");
        assert_eq!(e2e.tenant_char_size(&t), unit);
        assert_eq!(reachable_chars(&e2e, "T"), unit);
        assert_tree_prefix_closed_and_non_empty(&e2e);
    }
}
