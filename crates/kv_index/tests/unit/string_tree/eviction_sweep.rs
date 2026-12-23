use super::*;

const UNIT: usize = 1 + NODE_WEIGHT;

struct DoneOnDrop<'a>(&'a AtomicBool);

impl Drop for DoneOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn snap(edge: &str, tenants: &[(&str, u64)], child_count: u32) -> SnapshotNode {
    SnapshotNode {
        edge: edge.to_string(),
        tenants: tenants.iter().map(|&(t, ts)| (t.to_string(), ts)).collect(),
        child_count,
    }
}

fn restored(nodes: Vec<SnapshotNode>) -> Tree {
    Tree::from_snapshot(&TreeSnapshot { nodes })
}

fn child(node: &NodeRef, key: char) -> NodeRef {
    Arc::clone(node.children.get(&key).unwrap().value())
}

fn owns(node: &NodeRef, tenant: &str) -> bool {
    node.tenant_last_access_time.contains_key(tenant)
}

fn strip(tree: &Tree, node: &NodeRef, name: &str) {
    let removed = tree.remove_tenant_from_node(node, &tenant(name));
    tree.sub_tenant_chars(&tenant(name), removed);
}

/// An empty node of `text` under `parent` that no edge names.
fn unlinked(parent: &NodeRef, text: &str) -> NodeRef {
    Arc::new(Node {
        children: new_children_map(),
        text: RwLock::new(NodeText::new(text.to_string())),
        tenant_last_access_time: new_tenant_map(),
        parent: RwLock::new(Some(Arc::downgrade(parent))),
        parent_ptr: AtomicUsize::new(Arc::as_ptr(parent) as usize),
        last_tenant: RwLock::new(None),
        leaf_state: AtomicU32::new(0),
        path_hash: AtomicU64::new(0),
    })
}

/// The gate leaves a parked sweep meets first: `0` is the tree's oldest entry, `1` the next.
fn gates(first: &str, second: &str) -> [SnapshotNode; 2] {
    [snap("0", &[(first, 1)], 0), snap("1", &[(second, 2)], 0)]
}

/// Waits until the sweep has evicted the gate leaf `0`: its scan is over, and it cannot pass
/// the gate leaf `1` while the caller holds that leaf's text lock.
fn wait_parked(tree: &Tree, done: &AtomicBool) {
    assert!(wait_until(|| {
        !tree.root.children.contains_key(&'0') || done.load(Ordering::Acquire)
    }));
    assert!(
        !done.load(Ordering::Acquire),
        "the sweep ended before it met the second gate"
    );
}

/// Runs `sweep` on a thread, parks it after its scan, runs `meanwhile`, lets it finish.
fn parked_sweep<R: Send>(
    tree: &Tree,
    sweep: impl FnOnce() -> R + Send,
    meanwhile: impl FnOnce(),
) -> R {
    let gate = child(&tree.root, '1');
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let hold = gate.text.write();
        let sweeper = scope.spawn(|| {
            let _done = DoneOnDrop(&done);
            sweep()
        });
        wait_parked(tree, &done);
        meanwhile();
        drop(hold);
        sweeper.join().unwrap()
    })
}

fn assert_waits_for_sweep(tree: &Tree, progress: &AtomicUsize) {
    thread::sleep(Duration::from_millis(30));
    assert!(tree.quiesce.sweeping.is_locked());
    assert_eq!(progress.load(Ordering::Acquire), 0);
}

/// The scan's queue as sorted `(tenant, node text)` pairs.
fn queued(tree: &Tree, only: Option<&str>) -> Vec<(String, String)> {
    let mut leaves: Vec<(String, String)> = tree
        .scan_leaves(only.map(tenant).as_ref())
        .into_iter()
        .map(|Reverse(entry)| {
            let text = entry.node.text.read().as_str().to_string();
            (entry.tenant.to_string(), text)
        })
        .collect();
    leaves.sort();
    leaves
}

#[test]
fn test_scan_leaves_queues_a_tenant_only_where_no_child_owns_it() {
    let pairs = |leaves: &[(&str, &str)]| -> Vec<(String, String)> {
        let owned = |&(tenant, text): &(&str, &str)| (tenant.to_string(), text.to_string());
        leaves.iter().map(owned).collect()
    };
    let tree = Tree::new();
    tree.insert_text("hello", "tenant1");
    tree.insert_text("hello", "tenant2");
    // The split leaves `h` owned by both tenants, each with a child that owns it too.
    tree.insert_text("hi", "tenant1");

    assert_eq!(
        queued(&tree, None),
        pairs(&[("tenant1", "ello"), ("tenant1", "i"), ("tenant2", "ello")])
    );
    assert_eq!(
        queued(&tree, Some("tenant1")),
        pairs(&[("tenant1", "ello"), ("tenant1", "i")])
    );
    assert_eq!(
        queued(&tree, Some("tenant2")),
        pairs(&[("tenant2", "ello")])
    );
    assert!(queued(&tree, Some("tenant3")).is_empty());
}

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
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&(3 * UNIT)));

    tree.evict_by_tenant(&t1, 2 * UNIT);
    assert_eq!(tree.get_tenant_char_count().get("t1"), Some(&(2 * UNIT)));
    assert_eq!(tree.total_char_size(), 2 * UNIT);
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

    tree.evict_by_tenant(&t1, size_ab + UNIT);
    assert_eq!(
        tree.get_tenant_char_count().get("t1"),
        Some(&(size_ab + UNIT))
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
    assert!(child(&tree.root, 'a').children.is_empty());

    let promo = Tree::new();
    promo.insert_text("p", "t1");
    promo.insert_text("pq", "t1");
    promo.insert_text("r", "t1");
    promo.insert_text("s", "t1");

    promo.evict_by_tenant(&t1, 2 * UNIT);
    assert_eq!(promo.get_tenant_char_count().get("t1"), Some(&(2 * UNIT)));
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
    let t2_expected = size_hello + size_world + size_there;

    assert_eq!(
        tree.get_tenant_char_count().get("t1"),
        Some(&(size_hello + size_world + UNIT))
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
fn test_evict_detaches_the_ownerless_chain_above_the_last_leaf() {
    for by_size in [false, true] {
        // `g` and `p` own nothing: only the leaf below them keeps them in the tree.
        let tree = restored(vec![
            snap("", &[], 2),
            snap("g", &[], 1),
            snap("p", &[], 1),
            snap("c", &[("T", 5)], 0),
            snap("z", &[("U", 9)], 0),
        ]);
        if by_size {
            tree.evict_tenant_by_size(UNIT);
        } else {
            tree.evict_by_tenant(&tenant("T"), 0);
        }
        assert!(!tree.root.children.contains_key(&'g'));
        assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "gpc"), None);
        assert_eq!(tree.prefix_match_tenant("z", "U"), "z");
        assert_eq!(tree.total_char_size(), UNIT);
        assert_tenant_counts_match(&tree);
    }

    let chain = Tree::new();
    chain.insert_text("a", "t1");
    chain.insert_text("ab", "t1");
    strip(&chain, &child(&chain.root, 'a'), "t1");
    chain.evict_tenant_by_size(0);
    assert!(chain.root.children.is_empty());
    assert_eq!(chain.total_char_size(), 0);
}

#[test]
fn test_evict_tenant_by_size_takes_leaves_and_promoted_parents_by_age() {
    let build = || {
        restored(vec![
            snap("", &[("T", 0), ("U", 0)], 2),
            snap("a", &[("T", 10), ("U", 3)], 2),
            snap("b", &[("T", 5)], 0),
            snap("c", &[("U", 7)], 0),
            snap("z", &[("T", 6)], 0),
        ])
    };

    // `b` (5) and `z` (6) go; `c` (7) and both owners of `a`, which still has a child, stay.
    let tree = build();
    tree.evict_tenant_by_size(3 * UNIT);
    let a = child(&tree.root, 'a');
    assert!(owns(&a, "T") && owns(&a, "U"));
    assert!(!a.children.contains_key(&'b') && a.children.contains_key(&'c'));
    assert!(!tree.root.children.contains_key(&'z'));
    assert_eq!(tree.total_char_size(), 3 * UNIT);

    // In one sweep: once `c` goes, U's stamp on `a` (3) is older than T's (10).
    let tree = build();
    tree.evict_tenant_by_size(UNIT);
    let a = child(&tree.root, 'a');
    assert!(owns(&a, "T") && !owns(&a, "U"));
    assert!(a.children.is_empty());
    assert_eq!(tree.tenant_char_size(&tenant("T")), UNIT);
    assert_eq!(tree.tenant_char_size(&tenant("U")), 0);

    tree.evict_tenant_by_size(0);
    assert!(tree.root.children.is_empty());
    assert!(owns(&tree.root, "T") && owns(&tree.root, "U"));
    assert_tenant_counts_match(&tree);
}

#[test]
fn test_evict_empties_a_deep_chain_in_one_sweep() {
    let texts = ["a", "ab", "abc", "abcd", "abcde", "abcdef"];
    for by_size in [false, true] {
        let tree = Tree::new();
        for text in texts {
            tree.insert_text(text, "T");
        }
        let leaf = path_nodes(&tree, "abcdef").pop().unwrap();
        EVICT_PROBES.set(0);
        if by_size {
            tree.evict_tenant_by_size(0);
        } else {
            tree.evict_by_tenant(&tenant("T"), 0);
        }
        // One detach a node, each parent queued as its only child goes; the scan for one tenant
        // also looks at the one child of each node above the leaf.
        let scan = if by_size { 0 } else { texts.len() - 1 };
        assert_eq!(EVICT_PROBES.get(), texts.len() + scan);
        assert!(tree.root.children.is_empty());
        assert_eq!(tree.total_char_size(), 0);
        assert!(owns(&tree.root, "T"));
        assert!(leaf
            .parent
            .read()
            .as_ref()
            .is_some_and(|p| p.upgrade().is_none()));
    }
}

#[test]
fn test_detach_if_empty_tells_detached_from_still_owned_from_not_linked() {
    let tree = Tree::new();
    tree.insert_text_with_hash("alpha", "T", 0xfeed_face_cafe_0001);
    let alpha = child(&tree.root, 'a');
    EVICT_PROBES.set(0);

    assert_eq!(tree.detach_if_empty(&tree.root, 'a', &alpha), Some(false));
    assert!(tree.root.children.contains_key(&'a'));
    assert_eq!(tree.hashed_paths(), 1);

    strip(&tree, &alpha, "T");
    let decoy = unlinked(&tree.root, "alpha");
    assert_eq!(tree.detach_if_empty(&tree.root, 'a', &decoy), None);
    assert!(tree.root.children.contains_key(&'a'));
    assert_eq!(tree.hashed_paths(), 1);

    assert_eq!(tree.detach_if_empty(&tree.root, 'a', &alpha), Some(true));
    assert!(tree.root.children.is_empty());
    assert_eq!(tree.hashed_paths(), 0);
    assert_eq!(tree.detach_if_empty(&tree.root, 'a', &alpha), None);
    assert_eq!(EVICT_PROBES.get(), 4);

    // A node that left the tree is tried once and given up; the root is never tried.
    EVICT_PROBES.set(0);
    tree.detach_empty_ancestors(&alpha);
    assert_eq!(EVICT_PROBES.get(), 1);
    tree.detach_empty_ancestors(&Tree::new().root);
    assert_eq!(EVICT_PROBES.get(), 1);
}

#[test]
fn test_detach_empty_ancestors_stops_at_the_first_ancestor_that_holds_something() {
    let tree = restored(vec![
        snap("", &[], 1),
        snap("k", &[("U", 1)], 1),
        snap("g", &[], 1),
        snap("p", &[], 1),
        snap("c", &[("T", 5)], 0),
    ]);
    let nodes = path_nodes(&tree, "kgpc");
    tree.detach_empty_ancestors(&nodes[3]);
    assert!(nodes[2].children.contains_key(&'c'));

    strip(&tree, &nodes[3], "T");
    EVICT_PROBES.set(0);
    tree.detach_empty_ancestors(&nodes[3]);
    assert_eq!(EVICT_PROBES.get(), 3);
    assert!(nodes[0].children.is_empty());
    assert!(tree.root.children.contains_key(&'k'));
    assert_eq!(tree.prefix_match_tenant("kgpc", "U"), "k");
}

#[test]
fn test_detach_empty_ancestors_follows_a_node_that_a_split_moved() {
    let t2 = intern_tenant("t2");
    for (idx, (full, prefix, suffix)) in [("abcdef", "abc", "def"), ("aaab", "aa", "ab")]
        .into_iter()
        .enumerate()
    {
        let tree = Tree::new();
        let path_hash = 0xbeef_0000 + idx as u64 + 1;
        tree.insert_text_with_hash(full, "t1", path_hash);
        let node = child(&tree.root, 'a');
        strip(&tree, &node, "t1");
        assert!(node.is_empty());

        let split_node = unlinked(&tree.root, prefix);
        split_node
            .tenant_last_access_time
            .insert(t2.clone(), get_epoch());
        let suffix_first = suffix.chars().next().unwrap();

        let done = AtomicBool::new(false);
        thread::scope(|scope| {
            let Entry::Occupied(mut entry) = tree.root.children.entry('a') else {
                panic!("expected 'a' edge");
            };
            let detacher = scope.spawn(|| {
                let _done = DoneOnDrop(&done);
                tree.detach_empty_ancestors(&node);
            });
            // The detacher holds the parent it read and waits for the edge held here.
            assert!(wait_until(|| {
                Arc::strong_count(&tree.root) >= 2 || done.load(Ordering::Acquire)
            }));
            assert!(!done.load(Ordering::Acquire));
            split_node.children.insert(suffix_first, Arc::clone(&node));
            let mut text_guard = node.text.write();
            *node.parent.write() = Some(Arc::downgrade(&split_node));
            node.parent_ptr
                .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
            *text_guard = NodeText::new(suffix.to_string());
            drop(text_guard);
            tree.add_tenant_chars(&t2, prefix.chars().count() + NODE_WEIGHT);
            entry.insert(Arc::clone(&split_node));
            drop(entry);
            detacher.join().unwrap();
        });

        assert!(
            split_node.children.is_empty(),
            "case ({full}): the empty suffix must leave its new parent"
        );
        assert!(tree.root.children.contains_key(&'a'));
        assert_eq!(tree.hashed_paths(), 0);
        assert!(tree.entry_by_hash(path_hash).is_none());
        assert_eq!(tree.prefix_match_tenant(full, "t2"), prefix);
    }
}

#[test]
fn test_detach_empty_ancestors_leaves_a_node_that_an_insert_refilled() {
    let tree = Tree::new();
    tree.insert_text("p", "t1");
    tree.insert_text("px", "t1");
    let node_p = child(&tree.root, 'p');
    let node_x = child(&node_p, 'x');
    strip(&tree, &node_x, "t1");
    strip(&tree, &node_p, "t1");

    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let entry = tree.root.children.entry('p');
        let detacher = scope.spawn(|| {
            let _done = DoneOnDrop(&done);
            tree.detach_empty_ancestors(&node_x);
        });
        assert!(wait_until(|| {
            Arc::strong_count(&tree.root) >= 2 || done.load(Ordering::Acquire)
        }));
        assert!(!done.load(Ordering::Acquire));
        assert!(node_p.children.is_empty());
        let t2 = intern_tenant("t2");
        node_p
            .tenant_last_access_time
            .insert(t2.clone(), get_epoch());
        tree.add_tenant_chars(&t2, UNIT);
        drop(entry);
        detacher.join().unwrap();
    });
    assert!(tree.root.children.contains_key(&'p'));
    assert_eq!(tree.prefix_match_tenant("p", "t2"), "p");
}

#[test]
fn test_evict_tenant_by_size_walks_no_chain_of_alternating_owners_twice() {
    let n = 256usize;
    for deepest_oldest in [true, false] {
        let mut nodes = vec![snap("", &[], 2)];
        for i in 0..n {
            let owner = if i % 2 == 0 { "T" } else { "U" };
            let stamp = if deepest_oldest { n + 2 - i } else { i + 3 };
            nodes.push(snap("n", &[(owner, stamp as u64)], u32::from(i + 1 < n)));
        }
        nodes.push(snap("z", &[("Z", (n + 3) as u64)], 0));
        let tree = restored(nodes);

        EVICT_PROBES.set(0);
        tree.evict_tenant_by_size(0);
        // Deepest first, each node is childless at its turn: one detach each. Shallowest
        // first, a node and then its parent look at one child, and the last detaches the chain.
        let expected = if deepest_oldest { n + 1 } else { 3 * n - 2 };
        assert_eq!(EVICT_PROBES.get(), expected);
        assert!(tree.root.children.is_empty());
        assert_eq!(tree.total_char_size(), 0);
    }
}

#[test]
fn test_evict_meets_a_prefix_that_a_split_made_after_the_scan() {
    // By size: the split hands T's stamp (3) to the new prefix `a`, so `a` goes before `z` (9).
    let mut nodes = vec![snap("", &[], 4)];
    nodes.extend(gates("G0", "G1"));
    nodes.extend([snap("ab", &[("T", 3)], 0), snap("z", &[("T", 9)], 0)]);
    let tree = restored(nodes);
    parked_sweep(
        &tree,
        || tree.evict_tenant_by_size(2 * UNIT),
        || tree.insert_text("a", "U"),
    );
    let a = child(&tree.root, 'a');
    assert!(!owns(&a, "T") && owns(&a, "U"));
    assert!(a.children.is_empty());
    assert_eq!(tree.prefix_match_tenant("z", "T"), "z");
    assert_eq!(tree.tenant_char_size(&tenant("T")), UNIT);
    assert_eq!(tree.total_char_size(), 2 * UNIT);
    assert_tenant_counts_match(&tree);

    // By tenant, with two prefixes made one above the other.
    let mut nodes = vec![snap("", &[], 4)];
    nodes.extend(gates("T", "T"));
    nodes.extend([snap("xyz", &[("T", 3)], 0), snap("w", &[("T", 9)], 0)]);
    let tree = restored(nodes);
    parked_sweep(
        &tree,
        || tree.evict_by_tenant(&tenant("T"), UNIT),
        || {
            tree.insert_text("xy", "U");
            tree.insert_text("x", "U");
        },
    );
    assert_eq!(tree.prefix_match_tenant("xyz", "T"), "");
    assert_eq!(tree.prefix_match_tenant("xy", "U"), "xy");
    assert_eq!(tree.prefix_match_tenant("w", "T"), "w");
    assert!(path_nodes(&tree, "xy")[1].children.is_empty());
    assert_eq!(tree.tenant_char_size(&tenant("T")), UNIT);
    assert_tenant_counts_match(&tree);
}

#[test]
fn test_evict_queues_the_parent_that_lost_a_leaf_which_a_split_then_moved() {
    let tree = Arc::new(restored(vec![
        snap("", &[], 2),
        snap("p", &[("T", 5)], 1),
        snap("nm", &[("T", 3)], 0),
        snap("z", &[("T", 9)], 0),
    ]));
    let _clear = ClearEvictHookOnDrop;
    let (hooked, mut fired) = (Arc::clone(&tree), false);
    BEFORE_EVICT_PARENT_READ_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            // Once, right after `nm` lost T: U's insert splits it, so its parent is a new `n`.
            if !std::mem::replace(&mut fired, true) {
                hooked.insert_text("pn", "U");
            }
        }));
    });
    // `p` (5) lost its only child of T and goes before `z` (9), though `nm` now hangs below `n`.
    tree.evict_tenant_by_size(3 * UNIT);
    let p = child(&tree.root, 'p');
    assert!(!owns(&p, "T") && owns(&p, "U"));
    assert_eq!(tree.prefix_match_tenant("z", "T"), "z");
    assert_eq!(tree.prefix_match_tenant("pn", "U"), "pn");
    assert!(child(&p, 'n').children.is_empty());
    assert_eq!(tree.total_char_size(), 3 * UNIT);
    assert_tenant_counts_match(&tree);
}

#[test]
fn test_evict_skips_a_leaf_that_an_insert_extended_and_leaves_it_to_the_next_sweep() {
    let build = || {
        let mut nodes = vec![snap("", &[], 5)];
        nodes.extend(gates("G0", "G1"));
        nodes.extend([
            snap("n", &[("T", 3)], 0),
            snap("y", &[("T", 5)], 0),
            snap("z", &[("T", 7)], 0),
        ]);
        restored(nodes)
    };

    // `n` is the oldest entry behind the gates, but it has a child of T by then: `y` goes.
    let tree = build();
    parked_sweep(
        &tree,
        || tree.evict_tenant_by_size(3 * UNIT),
        || tree.insert_text("nx", "T"),
    );
    assert_eq!(tree.prefix_match_tenant("nx", "T"), "nx");
    assert!(!tree.root.children.contains_key(&'y'));
    assert!(tree.root.children.contains_key(&'z'));
    assert_eq!(tree.total_char_size(), 3 * UNIT);

    // Down to nothing, the sweep still leaves `n` and the `x` inserted below it; the next takes
    // them.
    let tree = build();
    parked_sweep(
        &tree,
        || tree.evict_tenant_by_size(0),
        || tree.insert_text("nx", "T"),
    );
    assert_eq!(tree.prefix_match_tenant("nx", "T"), "nx");
    assert_eq!(tree.total_char_size(), 2 * UNIT);
    tree.evict_tenant_by_size(0);
    assert!(tree.root.children.is_empty());
    assert_eq!(tree.total_char_size(), 0);
}

#[test]
fn test_evict_detaches_a_node_that_an_insert_owned_while_its_detach_waited() {
    let tree = Tree::new();
    tree.insert_text("0", "G");
    tree.insert_text_with_hash("a", "T", 0xdead);
    let a = child(&tree.root, 'a');
    let done = AtomicBool::new(false);
    thread::scope(|scope| {
        let hold = a.text.write();
        let sweeper = scope.spawn(|| {
            let _done = DoneOnDrop(&done);
            tree.evict_tenant_by_size(0);
        });
        wait_parked(&tree, &done);
        // The insert takes the edge of `a` and waits for its text: it owns `a` before the
        // sweep, which empties `a` first or not, can take the edge to detach it.
        let inserter = scope.spawn(|| tree.insert_text("a", "V"));
        assert!(wait_until(|| tree.root.children.try_get(&'a').is_locked()));
        drop(hold);
        sweeper.join().unwrap();
        inserter.join().unwrap();
    });
    // `a` stays for its new owner, and goes when the next sweep takes that owner.
    assert!(owns(&a, "V") && !owns(&a, "T"));
    assert_eq!(tree.prefix_match_tenant("a", "V"), "a");
    assert_eq!(tree.total_char_size(), UNIT);
    tree.evict_tenant_by_size(0);
    assert_eq!(tree.total_char_size(), 0);
    assert!(tree.root.children.is_empty());
    assert_eq!(<Tree as RadixTree>::prefix_match(&tree, "a"), None);
    assert_eq!(tree.hashed_paths(), 0);
}

/// Under `t`, U's branch `a`, `b` leads to `d`, `m`, `c` of T; `z` is T's newest leaf.
fn overlapped_tree() -> Tree {
    let mut nodes = vec![snap("", &[], 4)];
    nodes.extend(gates("G0", "G1"));
    nodes.extend([
        snap("t", &[("T", u64::MAX - 10), ("U", 17)], 2),
        snap("s", &[("T", 16)], 0),
        snap("a", &[("U", 15)], 1),
        snap("b", &[("U", 14)], 1),
        snap("d", &[("T", 12), ("V", 13)], 1),
        snap("m", &[("T", 11)], 1),
        snap("c", &[("T", 10)], 0),
        snap("z", &[("T", u64::MAX - 2)], 0),
    ]);
    restored(nodes)
}

fn late_branch() -> TreeSnapshot {
    TreeSnapshot {
        nodes: vec![
            snap("", &[], 1),
            snap("t", &[], 1),
            snap("a", &[], 1),
            snap("b", &[("T", 100)], 0),
        ],
    }
}

#[test]
fn test_overlapping_sweeps_wait_and_the_newest_leaf_outlives_older_ones() {
    let tree = overlapped_tree();
    let progress = AtomicUsize::new(0);
    thread::scope(|outer| {
        let mut overlap = None;
        parked_sweep(
            &tree,
            || tree.evict_tenant_by_size(4 * UNIT),
            || {
                tree.insert_text("tsx", "T");
                overlap = Some(outer.spawn(|| {
                    tree.evict_by_tenant(&tenant("V"), 0);
                    progress.fetch_add(1, Ordering::AcqRel);
                    tree.evict_by_tenant(&tenant("T"), 2 * UNIT);
                    tree.merge_snapshot(&late_branch());
                }));
                assert_waits_for_sweep(&tree, &progress);
                assert!(owns(&path_nodes(&tree, "tabd")[3], "V"));
            },
        );
        overlap.unwrap().join().unwrap();
    });
    // The first sweep left `t`, `s`, `x`, `z` to T (`s` had a child by then); the sweep of T
    // then took `x` and `s`; the merge brought `b` back.
    assert_eq!(tree.prefix_match_tenant("z", "T"), "z");
    assert_eq!(tree.prefix_match_tenant("tsx", "T"), "t");
    let nodes = path_nodes(&tree, "tab");
    assert!(nodes[1].tenant_last_access_time.is_empty() && owns(&nodes[2], "T"));
    assert_eq!(tree.tenant_char_size(&tenant("T")), 3 * UNIT);
    assert_eq!(tree.total_char_size(), 3 * UNIT);
    assert_tenant_counts_match(&tree);
}

#[test]
fn test_overlapping_sweeps_wait_and_sweeps_to_zero_strand_nothing() {
    let tree = overlapped_tree();
    let (progress, merge_now) = (AtomicUsize::new(0), AtomicBool::new(false));
    thread::scope(|outer| {
        let mut overlap = None;
        parked_sweep(
            &tree,
            || tree.evict_tenant_by_size(0),
            || {
                tree.insert_text("tsx", "T");
                overlap = Some(outer.spawn(|| {
                    tree.evict_by_tenant(&tenant("V"), 0);
                    progress.fetch_add(1, Ordering::AcqRel);
                    tree.evict_by_tenant(&tenant("T"), 2 * UNIT);
                    progress.fetch_add(1, Ordering::AcqRel);
                    assert!(wait_until(|| merge_now.load(Ordering::Acquire)));
                    tree.merge_snapshot(&late_branch());
                }));
                assert_waits_for_sweep(&tree, &progress);
            },
        );
        // The first sweep left only the branch that the insert extended, `t`, `s`, `x`; the
        // sweep of T took `x`; a later sweep to zero takes the rest.
        assert!(wait_until(|| progress.load(Ordering::Acquire) == 2));
        assert_eq!(tree.prefix_match_tenant("tsx", "T"), "ts");
        assert_eq!(tree.total_char_size(), 2 * UNIT);
        tree.evict_tenant_by_size(0);
        assert_eq!(tree.total_char_size(), 0);
        assert!(tree.root.children.is_empty());
        merge_now.store(true, Ordering::Release);
        overlap.unwrap().join().unwrap();
    });
    assert_eq!(tree.total_char_size(), UNIT);
    assert!(owns(&path_nodes(&tree, "tab")[2], "T"));
    assert_tenant_counts_match(&tree);
}

#[test]
fn test_overlapping_sweeps_wait_and_the_sweep_stays_linear_on_a_long_branching_chain() {
    let n = 128usize;
    // `a` with a leaf `z` and a chain `c`, `c`, ... of T; each link has a second owner, V0 or
    // V1 in turn, and a branch `m`, `l` of T. The `l` leaves are the oldest behind the gates.
    let mut nodes = vec![snap("", &[], 3)];
    nodes.extend(gates("G0", "G1"));
    nodes.extend([
        snap("a", &[("T", 9_000), ("U", 9_001)], 2),
        snap("z", &[("T", 9_500)], 0),
    ]);
    for i in 1..n {
        let second = if i % 2 == 0 { "V0" } else { "V1" };
        let stamps = [("T", 3_000 + i as u64), (second, 2_000 + i as u64)];
        nodes.push(snap("c", &stamps, 1 + u32::from(i + 1 < n)));
        nodes.push(snap("m", &[("T", 1_000 + i as u64)], 1));
        nodes.push(snap("l", &[("T", 10 + i as u64)], 0));
    }
    let tree = restored(nodes);

    let progress = AtomicUsize::new(0);
    let probes = thread::scope(|outer| {
        let mut overlap = None;
        let probes = parked_sweep(
            &tree,
            || {
                EVICT_PROBES.set(0);
                tree.evict_tenant_by_size(0);
                EVICT_PROBES.get()
            },
            || {
                overlap = Some(outer.spawn(|| {
                    tree.evict_by_tenant(&tenant("V0"), 0);
                    progress.fetch_add(1, Ordering::AcqRel);
                    tree.evict_by_tenant(&tenant("V1"), 0);
                    tree.evict_by_tenant(&tenant("T"), 2 * UNIT);
                }));
                assert_waits_for_sweep(&tree, &progress);
                assert_eq!(tree.tenant_char_size(&tenant("V0")), (n - 1) / 2 * UNIT);
            },
        );
        overlap.unwrap().join().unwrap();
        probes
    });
    assert!(probes <= 12 * n, "{probes} probes for a chain of {n}");
    assert!(tree.root.children.is_empty());
    assert_eq!(tree.total_char_size(), 0);
}

fn assert_no_empty_node_attached(tree: &Tree) {
    let mut stack = vec![Arc::clone(&tree.root)];
    while let Some(node) = stack.pop() {
        for child in &node.children {
            let text = child.text.read().as_str().to_string();
            assert!(!child.is_empty(), "empty node {text:?} is attached");
            stack.push(Arc::clone(child.value()));
        }
    }
}

#[test]
fn test_sweeps_purges_and_merges_beside_inserts_leave_no_empty_node_and_no_stranded_size() {
    let tree = Tree::new();
    let remote = Tree::new();
    for text in ["ab", "abc", "ad", "b"] {
        remote.insert_text(text, "M");
    }
    let texts = ["a", "ab", "abc", "abx", "ac", "b", "ba", "bab", "c"];
    let rounds = 2_000usize;
    let start = Barrier::new(5);
    thread::scope(|scope| {
        for (worker, name) in ["T0", "T1"].into_iter().enumerate() {
            let (tree, start) = (&tree, &start);
            scope.spawn(move || {
                start.wait();
                for i in 0..4 * rounds {
                    tree.insert_text(texts[(7 * i + 3 * worker) % texts.len()], name);
                }
            });
        }
        scope.spawn(|| {
            start.wait();
            for i in 0..rounds {
                tree.evict_tenant_by_size((i % 5) * UNIT);
            }
        });
        scope.spawn(|| {
            start.wait();
            for i in 0..rounds {
                let name = tenant(["T0", "T1", "M"][i % 3]);
                if i % 16 == 15 {
                    tree.remove_tenant_all(&name);
                } else {
                    tree.evict_by_tenant(&name, (i % 3) * UNIT);
                }
            }
        });
        scope.spawn(|| {
            start.wait();
            for _ in 0..rounds {
                tree.merge_tree(&remote);
            }
        });
    });

    assert_no_empty_node_attached(&tree);
    // Sweeps, purges and merges alone touch M, and its size is exact. No inserting tenant is
    // charged for more than the tree holds.
    assert_eq!(
        tree.tenant_char_size(&tenant("M")),
        reachable_chars(&tree, "M")
    );
    for name in ["T0", "T1"] {
        assert!(tree.tenant_char_size(&tenant(name)) <= reachable_chars(&tree, name));
    }

    tree.evict_tenant_by_size(0);
    assert_eq!(tree.total_char_size(), 0);
    assert_no_empty_node_attached(&tree);
}
