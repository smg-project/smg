//! A `StringTree` lookup answers from one state of the tree: its length is the longest match of
//! that state, and every tenant it lists plus the one it names held that much in that same state.

use std::{collections::BTreeMap, rc::Rc};

use super::*;

thread_local! {
    /// In which gap of a hit to run what, counted from 0.
    pub(super) static HIT_GAPS: RefCell<(usize, Option<TestHook>)> =
        const { RefCell::new((0, None)) };
    pub(super) static FALLBACK_STEPS: RefCell<(usize, Option<TestHook>)> =
        const { RefCell::new((0, None)) };
    pub(super) static MISSING_CHILD_HOOK: RefCell<Option<TestHook>> =
        const { RefCell::new(None) };
    static FORCE_SAMPLE: Cell<bool> = const { Cell::new(false) };
}

fn take_step(cell: &'static LocalKey<RefCell<(usize, Option<TestHook>)>>) -> Option<TestHook> {
    cell.with(|cell| {
        let (gap, hook) = &mut *cell.borrow_mut();
        let is_here = *gap == 0;
        *gap = gap.saturating_sub(1);
        hook.take_if(|_| is_here)
    })
}

pub(in crate::string_tree) fn on_hit_gap() {
    if let Some(hook) = take_step(&HIT_GAPS) {
        hook();
    }
}

pub(in crate::string_tree) fn on_fallback_step() {
    if let Some(hook) = take_step(&FALLBACK_STEPS) {
        hook();
    }
}

pub(in crate::string_tree) fn on_missing_child_check() {
    if let Some(hook) = MISSING_CHILD_HOOK.with(|cell| cell.borrow_mut().take()) {
        hook();
    }
}

pub(in crate::string_tree) fn force_sample() -> bool {
    FORCE_SAMPLE.with(Cell::get)
}

pub(super) fn forbid_fallback(f: impl FnOnce()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
        }
    }
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            0,
            Some(Box::new(|| {
                panic!("re-entrant match_and_insert fell back while holding parent edge guard")
            })),
        );
    });
    let _reset = Reset;
    f();
}

pub(super) fn with_forced_sample<R>(f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_SAMPLE.with(|flag| flag.set(false));
        }
    }
    FORCE_SAMPLE.with(|flag| flag.set(true));
    let _reset = Reset;
    f()
}

/// The changes that make the tree, the prompt, and the changes inside the lookup. `+` inserts for a
/// tenant, `-` removes one, `<` evicts what was used least down to one entry less.
pub(super) const CASES: [(&str, &str, &str); 7] = [
    ("+t0:abcd +t0:abcdefgh", "abcdefgh", "+t1:abcdefxy -t0"),
    ("+t0:abcdefgh", "abc", "+t0:abcxy <"),
    ("+t0:abcdefgh +t1:abcd", "abcdefgh", "-t0"),
    ("+t0:abcd +t1:abcdefgh", "abcdefgh", "-t1"),
    ("+t0:abcdefgh", "abcdefgh", "+t1:abcdefgh -t0"),
    ("+t0:abcdefgh", "abcdefghij", "-t0"),
    ("+t0:a", "ab", "+t0:ab +t1:ab -t0"),
];

pub(super) fn apply(tree: &Tree, change: &str) {
    let (op, rest) = change.split_at(1);
    let (id, path) = rest.split_once(':').unwrap_or((rest, ""));
    match op {
        "+" => tree.insert_text(path, id),
        "-" => tree.remove_tenant_all(&tenant(id)),
        _ => tree.evict_tenant_by_size(tree.total_char_size() - 1),
    }
}

pub(super) type CharsHeld = BTreeMap<String, usize>;

/// Preserves empty edges via `snapshot()` and credits a node's tenants only when the overlap with
/// `prompt` extends strictly past its parent path, matching `exactness_trees::Reference::matched`.
pub(super) fn state(tree: &Tree, prompt: &str) -> CharsHeld {
    let snap = tree.snapshot();
    let mut stack: Vec<(String, usize, u32)> = Vec::new();
    let mut held = CharsHeld::new();
    for node in &snap.nodes {
        let (full, parent_len) = match stack.last_mut() {
            None => (String::new(), 0),
            Some((parent_path, parent_chars, rem)) => {
                *rem -= 1;
                let parent_len = *parent_chars;
                let mut s = String::with_capacity(parent_path.len() + node.edge.len());
                s.push_str(parent_path);
                s.push_str(&node.edge);
                if *rem == 0 {
                    stack.pop();
                }
                (s, parent_len)
            }
        };
        let shared = full
            .chars()
            .zip(prompt.chars())
            .take_while(|(a, b)| a == b)
            .count();
        if shared > parent_len {
            for (tenant, _) in &node.tenants {
                let most = held.entry(tenant.clone()).or_default();
                *most = shared.max(*most);
            }
        }
        if node.child_count > 0 {
            let chars = full.chars().count();
            stack.push((full, chars, node.child_count));
        }
    }
    held
}

pub(super) fn is_answer(hit: &PrefixMatchResult, states: &[CharsHeld]) -> bool {
    let len = hit.matched_char_count;
    let is_longest = |state: &CharsHeld| state.values().copied().max().unwrap_or(0) == len;
    let holds = |state: &CharsHeld| {
        let mut named = hit.matched_tenants.iter().chain([&hit.tenant]);
        named.all(|id| state.get(id.as_ref()) >= Some(&len))
    };
    let valid_in = |state: &CharsHeld| {
        is_longest(state)
            && if len == 0 {
                hit.matched_tenants.is_empty()
            } else {
                !hit.matched_tenants.is_empty() && holds(state)
            }
    };
    states.iter().any(valid_in)
}

fn count_fallback_steps(steps: Rc<Cell<usize>>) {
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            0,
            Some(Box::new(move || {
                steps.set(steps.get() + 1);
                count_fallback_steps(steps);
            })),
        );
    });
}

#[test]
fn a_lookup_answers_from_states_the_tree_was_in_while_it_ran() {
    let bogus_miss = PrefixMatchResult {
        tenant: tenant("empty"),
        matched_char_count: 0,
        input_char_count: 4,
        matched_tenants: vec![tenant("t0")],
    };
    assert!(!is_answer(&bogus_miss, &[CharsHeld::new()]));

    let (mut wrong, mut met) = (Vec::new(), 0);
    for (made, prompt, changes) in CASES {
        for gap in 0.. {
            let tree = Arc::new(Tree::new());
            made.split(' ').for_each(|change| apply(&tree, change));
            let states = Rc::new(RefCell::new(vec![state(&tree, prompt)]));
            let (inside, seen) = (Arc::clone(&tree), Rc::clone(&states));
            HIT_GAPS.with(|cell| {
                *cell.borrow_mut() = (
                    gap,
                    Some(Box::new(move || {
                        for change in changes.split(' ') {
                            apply(&inside, change);
                            seen.borrow_mut().push(state(&inside, prompt));
                        }
                    })),
                );
            });
            let hit = tree.match_prefix_with_counts(prompt);
            if HIT_GAPS.with(|cell| cell.take().1).is_some() {
                break;
            }
            met += 1;
            assert_eq!(hit.input_char_count, prompt.len());
            if !is_answer(&hit, &states.borrow()) {
                let len = hit.matched_char_count;
                wrong.push((changes, gap, len, hit.tenant, hit.matched_tenants));
            }
        }
    }
    assert_eq!(wrong, [], "(changes, gap, length, named, listed)");
    assert_eq!(met, 14, "gaps the changes ran in");
}

#[test]
fn a_hit_goes_no_further_than_somebody_holds() {
    let tree = Tree::new();
    tree.insert_text("abcd", "t0");
    tree.insert_text("abcdefgh", "t1");
    tree.insert_text("abcdefghijkl", "t1");
    // It leaves both emptied nodes in the tree.
    tree.evict_by_tenant(&tenant("t1"), 0);

    let hit = tree.match_prefix_with_counts("abcdefghijkl");
    assert_eq!((hit.matched_char_count, hit.input_char_count), (4, 12));
    assert_eq!(
        (hit.tenant, hit.matched_tenants),
        (tenant("t0"), vec![tenant("t0")])
    );

    // Fused match_and_insert obeys the same held-prefix guarantee.
    let fused = tree.match_and_insert_with("abcdefghijkl", |_| None);
    assert_eq!((fused.matched_char_count, fused.input_char_count), (4, 12));
    assert_eq!(
        (fused.tenant, fused.matched_tenants),
        (tenant("t0"), vec![tenant("t0")])
    );

    tree.evict_by_tenant(&tenant("t0"), 0);
    for miss in [
        tree.match_prefix_with_counts("abcdefghijkl"),
        tree.match_and_insert_with("abcdefghijkl", |_| None),
    ] {
        assert_eq!((miss.matched_char_count, miss.input_char_count), (0, 12));
        assert!(miss.matched_tenants.is_empty());
    }
}

#[test]
fn a_quiet_fast_path_checks_held_without_child_without_write_lock() {
    let tree = Tree::new();
    tree.insert_text("abcdefgh", "t0");
    let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let saw_unlocked = Rc::new(Cell::new(false));
    let (probe_node, flag) = (Arc::clone(&node), Rc::clone(&saw_unlocked));
    MISSING_CHILD_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            flag.set(probe_node.children.try_entry('z').is_some());
        }));
    });
    assert!(Tree::held_without_child(&node, 'z').is_some());
    assert!(
        saw_unlocked.get(),
        "held_without_child must not hold a shard write lock on read-only lookups"
    );
    // detach_if_empty must not detach a non-empty child even when pointers match.
    tree.detach_if_empty(&tree.root, &node);
    assert!(tree.root.children.contains_key(&'a'));

    // A concurrent child insert/detach bumps children_epoch and rejects held_without_child.
    let bump_node = Arc::clone(&node);
    MISSING_CHILD_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            bump_node.children_epoch.fetch_add(1, Ordering::SeqCst);
        }));
    });
    assert!(Tree::held_without_child(&node, 'z').is_none());

    tree.insert_text("abcdefghz", "t1");
    assert!(Tree::held_without_child(&node, 'z').is_none());

    for query in ["abc", "abcdefghx"] {
        FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, Some(Box::new(|| {}))));
        let hit = tree.match_prefix_with_counts(query);
        assert!(
            FALLBACK_STEPS.with(|cell| cell.take().1).is_some(),
            "quiescent {query} must stay on fast path"
        );
        assert!(hit.tenant == tenant("t0") || hit.tenant == tenant("t1"));
    }

    tree.evict_by_tenant(&tenant("t0"), 0);
    tree.evict_by_tenant(&tenant("t1"), 0);
    assert!(Tree::held_without_child(&node, 'q').is_none());

    // Quiescent fallback resolves in one lock_chunk pass and stops at a partial edge even when
    // that node has a child matching the tail char.
    let fb = Tree::new();
    fb.insert_text("abcd", "t0");
    fb.insert_text("abcdefgh", "t1");
    fb.evict_by_tenant(&tenant("t1"), 0);
    let steps = Rc::new(Cell::new(0usize));
    count_fallback_steps(Rc::clone(&steps));
    let hit = fb.match_prefix_with_counts("abcdefgh");
    FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
    assert_eq!((hit.matched_char_count, hit.tenant), (4, tenant("t0")));
    assert_eq!(steps.get(), 2, "single collect_from + lock_chunk pass");

    let part = Tree::new();
    part.insert_text("abx", "t0");
    part.insert_text("abxy", "t1");
    part.evict_by_tenant(&tenant("t0"), 0);
    part.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
    steps.set(0);
    count_fallback_steps(Rc::clone(&steps));
    let miss = part.match_prefix_with_counts("aby");
    FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
    assert_eq!(miss.matched_char_count, 0);
    assert!(miss.matched_tenants.is_empty());
    assert_eq!(steps.get(), 1, "partial edge must stop before child 'y'");

    // Deep quiescent fallback (36 edges) still resolves in a single iterative chunk frame.
    let deep = Tree::new();
    let mut prefix = String::new();
    for i in 0..35usize {
        prefix.push(char::from_u32('a' as u32 + (i % 26) as u32).unwrap());
        deep.insert_text(&prefix, "t0");
    }
    let deep_leaf = format!("{prefix}z");
    deep.insert_text(&deep_leaf, "t1");
    deep.evict_by_tenant(&tenant("t1"), 0);
    steps.set(0);
    count_fallback_steps(Rc::clone(&steps));
    let dhit = deep.match_prefix_with_counts(&deep_leaf);
    FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
    assert_eq!((dhit.matched_char_count, dhit.tenant), (35, tenant("t0")));
    assert_eq!(steps.get(), 36, "single iterative chunk for 36-edge tree");
}

pub(super) fn build_deep_chain(len: usize) -> String {
    (0..len)
        .map(|i| char::from_u32('a' as u32 + (i % 26) as u32).unwrap())
        .collect()
}

pub(super) fn insert_chain(tree: &Tree, chain: &str, from: usize, tenant_name: &str) {
    for len in from..=chain.len() {
        tree.insert_text(&chain[..len], tenant_name);
    }
}

#[test]
fn a_fallback_handles_deep_churn_and_budget_exhaustion_without_false_miss() {
    // Losing target between collect_from and lock_chunk re-reads the surviving ancestor.
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("ab", "t0");
        tree.insert_text("abcd", "t1");
        tree.insert_text("abcdef", "t2");
        tree.evict_by_tenant(&tenant("t2"), 0);
        let inside = Arc::clone(&tree);
        FALLBACK_STEPS.with(|cell| {
            *cell.borrow_mut() = (
                1,
                Some(Box::new(move || inside.remove_tenant_all(&tenant("t1")))),
            );
        });
        let hit = tree.match_prefix_with_counts("abcdef");
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!((hit.matched_char_count, hit.input_char_count), (2, 6));
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t0"), vec![tenant("t0")])
        );
    }

    let handle = thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            // High 2 schedule: c_1 ("a") held by t0, followed by a 34-edge chain replaced on
            // fallback. lock_chunk locks c_1 + c_2' and collects/locks all 33 remaining edges in
            // one child frame, never returning a false miss.
            {
                let chain = build_deep_chain(35);
                let tree = Arc::new(Tree::new());
                tree.insert_text(&chain[..1], "t0");
                insert_chain(&tree, &chain, 2, "churn");
                let nodes = path_nodes(&tree, &chain);
                assert_eq!(nodes.len(), 35);
                nodes[34].tenant_last_access_time.clear();
                let (inside, ch) = (Arc::clone(&tree), chain.clone());
                FALLBACK_STEPS.with(|cell| {
                    *cell.borrow_mut() = (
                        34,
                        Some(Box::new(move || {
                            inside.insert_text(&ch, "churn");
                            inside.remove_tenant_all(&tenant("churn"));
                            insert_chain(&inside, &ch, 2, "churn");
                            inside.evict_by_tenant(&tenant("churn"), 0);
                        })),
                    );
                });
                let hit = tree.match_prefix_with_counts(&chain);
                assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
                assert_eq!((hit.matched_char_count, hit.input_char_count), (1, 35));
                assert_eq!(
                    (hit.tenant, hit.matched_tenants),
                    (tenant("t0"), vec![tenant("t0")])
                );
            }

            // Deep all-unowned path resolves to root_miss on a 256 KiB stack.
            {
                let chain = build_deep_chain(36);
                let tree = Tree::new();
                tree.insert_text("zz", "t0");
                insert_chain(&tree, &chain, 1, "ghost");
                tree.evict_by_tenant(&tenant("ghost"), 0);
                let hit = tree.match_prefix_with_counts(&chain);
                assert_eq!((hit.matched_char_count, hit.input_char_count), (0, 36));
                assert!(hit.matched_tenants.is_empty());
                assert!(hit.tenant == tenant("t0") || hit.tenant == tenant("ghost"));
            }
        })
        .expect("spawn");
    handle.join().expect("churn thread");

    // Real 2-thread alternating "a" / "ab" ownership handoff with concurrent "abc" leaf
    // replacement (KZP8F + KlYyS): simultaneous path-tenant guards never see both empty.
    let tree = Arc::new(Tree::new());
    tree.insert_text("a", "t1");
    tree.insert_text("ab", "t1");
    tree.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
    let stop = Arc::new(AtomicBool::new(false));
    let (writer_tree, writer_stop) = (Arc::clone(&tree), Arc::clone(&stop));
    let writer = thread::spawn(move || {
        let t1 = tenant("t1");
        let churn = tenant("churn");
        while !writer_stop.load(Ordering::Relaxed) {
            writer_tree.insert_text("abc", "churn");
            writer_tree.insert_text("a", "t1");
            writer_tree.evict_by_tenant(&t1, NODE_WEIGHT + 1);
            writer_tree.remove_tenant_all(&churn);
            writer_tree.insert_text("ab", "t1");
            writer_tree.evict_by_tenant(&t1, NODE_WEIGHT + 1);
        }
    });
    for _ in 0..2_000usize {
        let hit = tree.match_prefix_with_counts("abc");
        assert!(
            hit.matched_char_count >= 1,
            "handoff + leaf churn must never produce a miss: {hit:?}"
        );
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().expect("writer thread");
}

#[test]
fn a_partial_match_on_an_unowned_edge_does_not_turn_into_a_shorter_hit() {
    let mut met = 0;
    for gap in 0.. {
        let tree = Arc::new(Tree::new());
        tree.insert_text("abx", "t0");
        tree.evict_by_tenant(&tenant("t0"), 0);
        let states = Rc::new(RefCell::new(vec![state(&tree, "aby")]));
        let (inside, seen) = (Arc::clone(&tree), Rc::clone(&states));
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                gap,
                Some(Box::new(move || {
                    inside.insert_text("aby", "t1");
                    seen.borrow_mut().push(state(&inside, "aby"));
                    inside.insert_text("abx", "t2");
                    seen.borrow_mut().push(state(&inside, "aby"));
                })),
            );
        });
        let hit = tree.match_prefix_with_counts("aby");
        if HIT_GAPS.with(|cell| cell.take().1).is_some() {
            break;
        }
        met += 1;
        assert!(is_answer(&hit, &states.borrow()), "gap={gap}, hit={hit:?}");
        assert_ne!(hit.matched_char_count, 2, "must not invent bogus length 2");
    }
    assert_eq!(met, 1, "reached lookup root_miss gap");

    let tree = Arc::new(Tree::new());
    tree.insert_text("abx", "t0");
    tree.evict_by_tenant(&tenant("t0"), 0);
    let inside = Arc::clone(&tree);
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            0,
            Some(Box::new(move || {
                inside.insert_text("aby", "t1");
                inside.insert_text("abx", "t2");
            })),
        );
    });
    let hit = tree.match_prefix_with_counts("aby");
    assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
    assert_eq!(hit.matched_char_count, 3);
}

#[test]
fn a_partial_hit_retries_if_its_edge_is_reparented_before_reading_holders() {
    let peer = Tree::new();
    peer.insert_text("a", "t9");
    peer.insert_text("ab", "t1");
    peer.remove_tenant_all(&tenant("t9"));
    peer.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
    let peer = Arc::new(peer);

    let tree = Arc::new(Tree::new());
    tree.insert_text("ab", "t0");
    let states = Rc::new(RefCell::new(vec![state(&tree, "ax")]));
    let (inside, seen, src) = (Arc::clone(&tree), Rc::clone(&states), Arc::clone(&peer));
    HIT_GAPS.with(|cell| {
        *cell.borrow_mut() = (
            1,
            Some(Box::new(move || {
                inside.merge_tree(&src);
                seen.borrow_mut().push(state(&inside, "ax"));
                inside.evict_by_tenant(&tenant("t0"), 0);
                seen.borrow_mut().push(state(&inside, "ax"));
            })),
        );
    });
    let hit = tree.match_prefix_with_counts("ax");
    assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
    assert!(is_answer(&hit, &states.borrow()), "hit={hit:?}");
    assert_eq!(hit.matched_char_count, 0);
    assert!(hit.matched_tenants.is_empty());
}

#[test]
fn a_full_edge_before_a_missing_child_does_not_survive_a_merge_graft() {
    let peer = Tree::new();
    peer.insert_text("a", "t9");
    peer.insert_text("ab", "t1");
    peer.remove_tenant_all(&tenant("t9"));
    peer.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
    let peer_nodes = path_nodes(&peer, "ab");
    assert!(peer_nodes[0].tenant_last_access_time.is_empty());
    assert!(peer_nodes[1].tenant_last_access_time.contains_key("t1"));
    assert!(
        state(&peer, "ax").is_empty(),
        "unowned parent must not credit descendant through overlap <= parent"
    );
    let peer = Arc::new(peer);

    let mut met = 0;
    for gap in 0.. {
        let tree = Arc::new(Tree::new());
        tree.insert_text("a", "t0");
        tree.evict_by_tenant(&tenant("t0"), 0);
        let states = Rc::new(RefCell::new(vec![state(&tree, "ab")]));
        let (inside, seen, src) = (Arc::clone(&tree), Rc::clone(&states), Arc::clone(&peer));
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                gap,
                Some(Box::new(move || {
                    inside.merge_tree(&src);
                    seen.borrow_mut().push(state(&inside, "ab"));
                    inside.insert_text("a", "t2");
                    seen.borrow_mut().push(state(&inside, "ab"));
                })),
            );
        });
        let hit = tree.match_prefix_with_counts("ab");
        if HIT_GAPS.with(|cell| cell.take().1).is_some() {
            break;
        }
        met += 1;
        assert!(is_answer(&hit, &states.borrow()), "gap={gap}, hit={hit:?}");
        assert_ne!(hit.matched_char_count, 1, "must not invent bogus length 1");
    }
    assert_eq!(met, 1, "reached lookup root_miss gap");

    let tree = Arc::new(Tree::new());
    tree.insert_text("a", "t0");
    tree.evict_by_tenant(&tenant("t0"), 0);
    let (inside, src) = (Arc::clone(&tree), Arc::clone(&peer));
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            0,
            Some(Box::new(move || {
                inside.merge_tree(&src);
                inside.insert_text("a", "t2");
            })),
        );
    });
    let hit = tree.match_prefix_with_counts("ab");
    assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
    assert_eq!(hit.matched_char_count, 2);
    assert_eq!(hit.tenant, tenant("t1"));
}

#[test]
fn a_missing_child_check_rejects_concurrent_child_churn_without_write_lock() {
    // Reproduces Kfvvk (no-merge race): t0 pauses at on_extend_publish, evict_by_tenant empties
    // "a", then inside held_without_child t0 links 'b' and t1 attaches "a"; longest moves
    // 0 -> 2 -> 0 -> 2 (never 1), and children_epoch rejects the fast path without a write lock.
    let tree = Arc::new(Tree::new());
    tree.insert_text("a", "t0");

    let (a_paused_tx, a_paused_rx) = mpsc::channel();
    let (a_go_tx, a_go_rx) = mpsc::channel();
    let ta_tree = Arc::clone(&tree);
    let ta = thread::spawn(move || {
        BEFORE_EXTEND_PUBLISH_HOOK.with(|c| {
            *c.borrow_mut() = Some(Box::new(move || {
                let _ = a_paused_tx.send(());
                let _ = a_go_rx.recv();
            }));
        });
        ta_tree.insert_text("ab", "t0");
    });
    a_paused_rx.recv().unwrap();

    tree.evict_by_tenant(&tenant("t0"), 0);
    let states = Rc::new(RefCell::new(vec![state(&tree, "ab")]));
    let (b_paused_tx, b_paused_rx) = mpsc::channel();
    let (b_go_tx, b_go_rx) = mpsc::channel();
    let tb_slot: Rc<RefCell<Option<thread::JoinHandle<()>>>> = Rc::new(RefCell::new(None));
    let saw_step1 = Rc::new(Cell::new(false));

    let (t1_tree, s1, tb_slot1, saw1) = (
        Arc::clone(&tree),
        Rc::clone(&states),
        Rc::clone(&tb_slot),
        Rc::clone(&saw_step1),
    );
    let (t2_tree, s2, saw2) = (Arc::clone(&tree), Rc::clone(&states), Rc::clone(&saw_step1));

    struct CleanHooks;
    impl Drop for CleanHooks {
        fn drop(&mut self) {
            MISSING_CHILD_HOOK.with(|c| *c.borrow_mut() = None);
            FALLBACK_STEPS.with(|c| *c.borrow_mut() = (0, None));
        }
    }
    let _clean = CleanHooks;

    // Fire Step 1 right inside held_without_child (after !contains_key('b'), before !is_empty()):
    // t0 links 'b' (bumping children_epoch) and t1 attaches "a", so !is_empty() reads true, yet
    // the children_epoch recheck rejects the stale absence check and falls back.
    MISSING_CHILD_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            saw1.set(true);
            let _ = a_go_tx.send(());
            ta.join().unwrap();
            s1.borrow_mut().push(state(&t1_tree, "ab"));
            let tb_tree = Arc::clone(&t1_tree);
            let tb = thread::spawn(move || {
                BEFORE_EXTEND_PUBLISH_HOOK.with(|c| {
                    *c.borrow_mut() = Some(Box::new(move || {
                        let _ = b_paused_tx.send(());
                        let _ = b_go_rx.recv();
                    }));
                });
                tb_tree.insert_text("ab", "t1");
            });
            b_paused_rx.recv().unwrap();
            *tb_slot1.borrow_mut() = Some(tb);
            s1.borrow_mut().push(state(&t1_tree, "ab"));
        }));
    });
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            0,
            Some(Box::new(move || {
                assert!(
                    saw2.get(),
                    "held_without_child must reach MISSING_CHILD_HOOK before fallback"
                );
                t2_tree.evict_by_tenant(&tenant("t1"), 0);
                s2.borrow_mut().push(state(&t2_tree, "ab"));
                t2_tree.evict_tenant_by_size(0);
                s2.borrow_mut().push(state(&t2_tree, "ab"));
                let _ = b_go_tx.send(());
                if let Some(tb) = tb_slot.borrow_mut().take() {
                    tb.join().unwrap();
                }
                s2.borrow_mut().push(state(&t2_tree, "ab"));
                t2_tree.insert_text("a", "t2");
                s2.borrow_mut().push(state(&t2_tree, "ab"));
            })),
        );
    });

    let hit = tree.match_prefix_with_counts("ab");
    assert!(MISSING_CHILD_HOOK.with(|c| c.borrow_mut().take()).is_none());
    assert!(FALLBACK_STEPS.with(|c| c.take().1).is_none());
    assert!(is_answer(&hit, &states.borrow()), "hit={hit:?}");
    assert_eq!(hit.matched_char_count, 2);
}

#[test]
fn a_fallback_hit_returns_while_a_whole_tree_pass_is_held_open() {
    let tree = Arc::new(Tree::new());
    tree.insert_text("cold/1", "victim");
    tree.insert_text("cold/2", "victim");
    tree.insert_text("hot/prefix", "keep");
    tree.insert_text("hot/prefix/tail", "ghost");
    tree.evict_by_tenant(&tenant("ghost"), 0);
    let keep_budget = tree.tenant_char_size(&tenant("keep"));

    let (paused_tx, paused_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let ev_tree = Arc::clone(&tree);
    let ev = thread::spawn(move || {
        let sent = Cell::new(false);
        BEFORE_EVICT_PARENT_READ_HOOK.with(|c| {
            *c.borrow_mut() = Some(Box::new(move || {
                if !sent.replace(true) {
                    paused_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                }
            }));
        });
        ev_tree.evict_tenant_by_size(keep_budget);
        BEFORE_EVICT_PARENT_READ_HOOK.with(|c| *c.borrow_mut() = None);
    });
    paused_rx.recv().unwrap();

    // Run lookup and unrelated insert on a worker thread with recv_timeout so a regression reports
    // a timeout and always releases eviction instead of deadlocking.
    let (done_tx, done_rx) = mpsc::channel();
    let hit_tree = Arc::clone(&tree);
    let worker = thread::spawn(move || {
        let mut worst = Duration::ZERO;
        let mut hit_lookup = None;
        for _ in 0..64 {
            let t0 = Instant::now();
            let hit = hit_tree.match_prefix_with_counts("hot/prefix/tail");
            worst = worst.max(t0.elapsed());
            hit_lookup = Some(hit);
        }
        // A single changed edge during lock_chunk still finishes inside budget without quiesce.
        let one_change_tree = Arc::clone(&hit_tree);
        FALLBACK_STEPS.with(|cell| {
            *cell.borrow_mut() = (
                1,
                Some(Box::new(move || {
                    let keep_node =
                        Arc::clone(one_change_tree.root.children.get(&'h').unwrap().value());
                    keep_node.children.remove(&'/');
                })),
            );
        });
        let changed = hit_tree.match_prefix_with_counts("hot/prefix/tail");
        let hook_fired = FALLBACK_STEPS.with(|cell| cell.take().1).is_none();
        let unrelated = hit_tree.match_and_insert("unrelated/req", "keep");
        let _ = done_tx.send((worst, hit_lookup.unwrap(), changed, hook_fired, unrelated));
    });
    let outcome = done_rx.recv_timeout(Duration::from_secs(2));

    let _ = release_tx.send(());
    ev.join().unwrap();
    let (worst, hit_lookup, changed, hook_fired, unrelated) =
        outcome.expect("lookup timed out while whole-tree eviction pass was held open");
    worker.join().unwrap();

    assert!(hook_fired, "1-edge change hook must run inside lock_chunk");
    assert!(
        worst < Duration::from_secs(1),
        "lookup stalled while whole-tree pass was held open: {worst:?}"
    );
    assert_eq!(hit_lookup.matched_char_count, 10);
    assert_eq!(
        (hit_lookup.tenant, hit_lookup.matched_tenants),
        (tenant("keep"), vec![tenant("keep")])
    );
    assert_eq!(
        (changed.matched_char_count, changed.tenant),
        (10, tenant("keep"))
    );
    assert_eq!(unrelated.input_char_count, "unrelated/req".len());
}

#[test]
fn a_fallback_revalidates_every_skipped_empty_node_and_keeps_deeper_partial_hits() {
    for (handoff_ab, expected_len) in [(false, 3), (true, 2)] {
        let tree = Arc::new(Tree::new());
        tree.insert_text("a", "t0");
        for text in ["ab", "abc", "abcd", "abcde", "abcd"] {
            tree.insert_text(text, "t1");
        }
        tree.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
        let nodes = path_nodes(&tree, "abcde");
        assert_eq!(nodes.len(), 5);
        assert!(nodes[1].tenant_last_access_time.is_empty());
        assert!(nodes[2].tenant_last_access_time.is_empty());
        assert!(nodes[3].tenant_last_access_time.contains_key("t1"));
        assert!(nodes[4].tenant_last_access_time.is_empty());

        let inside = Arc::clone(&tree);
        FALLBACK_STEPS.with(|step| {
            *step.borrow_mut() = (
                2,
                Some(Box::new(move || {
                    inside.insert_text("abc", "t1");
                    inside.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
                    if handoff_ab {
                        inside.insert_text("ab", "t1");
                        inside.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
                    }
                })),
            );
        });
        let hit = tree.match_prefix_with_counts("abcde");
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!(
            (hit.matched_char_count, hit.input_char_count),
            (expected_len, 5),
            "handoff_ab={handoff_ab}"
        );
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t1"), vec![tenant("t1")])
        );
    }

    // Deterministic partial-edge no-stamp check via `with_forced_sample` (independent of
    // process-global EPOCH_COUNTER concurrent test threads).
    let tree = Arc::new(Tree::new());
    tree.insert_text("ab", "t0");
    tree.insert_text("abcd", "t1");
    tree.insert_text("abcdefgh", "t1");
    tree.evict_by_tenant(&tenant("t1"), 0);
    let nodes = path_nodes(&tree, "abcdefgh");
    let before_stamp = 1u64;
    let leaf = Arc::clone(&nodes[2]);
    FALLBACK_STEPS.with(|step| {
        *step.borrow_mut() = (
            1,
            Some(Box::new(move || {
                leaf.tenant_last_access_time
                    .insert(intern_tenant("t2"), before_stamp);
            })),
        );
    });
    let hit = with_forced_sample(|| tree.match_prefix_with_counts("abcdefzz"));
    assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
    assert_eq!((hit.matched_char_count, hit.input_char_count), (6, 8));
    assert_eq!(
        (hit.tenant, hit.matched_tenants),
        (tenant("t2"), vec![tenant("t2")])
    );
    assert_eq!(
        nodes[2].tenant_last_access_time.get("t2"),
        Some(before_stamp),
        "partial match on deepest held node must not be stamped"
    );

    // Confirm a full-edge match on the same forced-sample path DOES stamp.
    nodes[2].tenant_last_access_time.clear();
    let full_before = nodes[0].tenant_last_access_time.get("t0").unwrap();
    let _ = Tree::next_stamp();
    let full_hit = with_forced_sample(|| tree.match_prefix_with_counts("abcdefzz"));
    assert_eq!(full_hit.matched_char_count, 2);
    assert!(nodes[0].tenant_last_access_time.get("t0").unwrap() > full_before);
}

#[test]
fn a_fallback_retries_when_a_visited_node_is_split_or_repopulated() {
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("abcd", "t0");
        tree.insert_text("abcdefgh", "t1");
        let (inside, inside2) = (Arc::clone(&tree), Arc::clone(&tree));
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                1,
                Some(Box::new(move || {
                    inside.remove_tenant_all(&tenant("t1"));
                    FALLBACK_STEPS.with(|step| {
                        *step.borrow_mut() = (
                            0,
                            Some(Box::new(move || {
                                inside2.insert_text("abcxy", "t2");
                                inside2.remove_tenant_all(&tenant("t0"));
                            })),
                        );
                    });
                })),
            );
        });
        let hit = tree.match_prefix_with_counts("abcdefgh");
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!((hit.matched_char_count, hit.input_char_count), (3, 8));
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t2"), vec![tenant("t2")])
        );
    }

    for (inserted, expected_len) in [("abcd", 4), ("abcxy", 3)] {
        let tree = Arc::new(Tree::new());
        tree.insert_text("ab", "t0");
        tree.insert_text("abcd", "t1");
        tree.insert_text("abcdef", "t1");
        tree.evict_by_tenant(&tenant("t1"), 0);
        let inside = Arc::clone(&tree);
        FALLBACK_STEPS.with(|step| {
            *step.borrow_mut() = (
                1,
                Some(Box::new(move || {
                    inside.insert_text(inserted, "t2");
                })),
            );
        });
        let hit = tree.match_prefix_with_counts("abcdef");
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!(
            (hit.matched_char_count, hit.input_char_count),
            (expected_len, 6),
            "{inserted}"
        );
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t2"), vec![tenant("t2")])
        );
    }

    // Replaced deeper child ending in a partial edge (c = 2, rem = "cde" -> input = 5).
    {
        let tree = Arc::new(Tree::new());
        tree.insert_text("ab", "t0");
        tree.insert_text("abcd", "t1");
        let inside = Arc::clone(&tree);
        FALLBACK_STEPS.with(|step| {
            *step.borrow_mut() = (
                1,
                Some(Box::new(move || {
                    inside.insert_text("abcd", "t1");
                    inside.remove_tenant_all(&tenant("t1"));
                    inside.insert_text("abcdef", "t2");
                })),
            );
        });
        tree.evict_by_tenant(&tenant("t1"), 0);
        let hit = tree.match_prefix_with_counts("abcde");
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!((hit.matched_char_count, hit.input_char_count), (5, 5));
        assert_eq!(hit.tenant, tenant("t2"));
    }
}

#[test]
fn a_hit_that_falls_back_to_a_held_node_uses_it() {
    let tree = Tree::new();
    tree.insert_text("abcd", "t0");
    tree.insert_text("abcdefgh", "t1");
    tree.evict_by_tenant(&tenant("t1"), 0);
    let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    *node.last_tenant.write() = Some(intern_tenant("stale"));
    let stamp = || node.tenant_last_access_time.get("t0").unwrap();
    let mut prev = stamp();
    let mut advances = 0usize;
    // Lookup stamps only ~1 in 8 calls (not 7 in 8).
    for _ in 0..64 {
        assert_eq!(
            tree.match_prefix_with_counts("abcdef").matched_char_count,
            4
        );
        let now = stamp();
        if now > prev {
            advances += 1;
            prev = now;
        }
    }
    assert!(
        (1..=24).contains(&advances),
        "expected ~1-in-8 sampling (1..=24 of 64), got {advances}"
    );
    assert_eq!(
        node.last_tenant.read().clone().map(TenantId::from),
        Some(tenant("t0"))
    );
}

#[test]
fn a_hit_remembers_whom_it_names_where_the_last_one_left() {
    let tree = Tree::new();
    for id in ["t0", "t1", "t2"] {
        tree.insert_text("abcd", id);
    }
    let left = tree.match_prefix_with_counts("abcd").tenant;
    tree.remove_tenant_all(&left);
    let named = tree.match_prefix_with_counts("abcd").tenant;
    assert_ne!(named, left);
    let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let remembered = node.last_tenant.read().clone().map(TenantId::from);
    assert_eq!(remembered, Some(named));
}
