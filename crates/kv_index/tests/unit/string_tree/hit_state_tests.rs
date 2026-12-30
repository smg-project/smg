//! A hit's length is the longest match of some moment of the call, and at some moment of the call
//! all the tenants it lists and the one it names held that much.

use std::{collections::BTreeMap, rc::Rc};

use super::*;

thread_local! {
    /// In which gap of a hit to run what, counted from 0.
    static HIT_GAPS: RefCell<(usize, Option<TestHook>)> = const { RefCell::new((0, None)) };
    static FALLBACK_STEPS: RefCell<(usize, Option<TestHook>)> = const { RefCell::new((0, None)) };
    static MISSING_CHILD_HOOK: RefCell<Option<TestHook>> = const { RefCell::new(None) };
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

/// The changes that make the tree, the prompt, and the changes inside the hit. `+` inserts for a
/// tenant, `-` removes one, `<` evicts what was used least down to one entry less.
const CASES: [(&str, &str, &str); 6] = [
    ("+t0:abcd +t0:abcdefgh", "abcdefgh", "+t1:abcdefxy -t0"),
    ("+t0:abcdefgh", "abc", "+t0:abcxy <"),
    ("+t0:abcdefgh +t1:abcd", "abcdefgh", "-t0"),
    ("+t0:abcd +t1:abcdefgh", "abcdefgh", "-t1"),
    ("+t0:abcdefgh", "abcdefgh", "+t1:abcdefgh -t0"),
    ("+t0:abcdefgh", "abcdefghij", "-t0"),
];

fn apply(tree: &Tree, change: &str) {
    let (op, rest) = change.split_at(1);
    let (id, path) = rest.split_once(':').unwrap_or((rest, ""));
    match op {
        "+" => tree.insert_text(path, id),
        "-" => tree.remove_tenant_all(&tenant(id)),
        _ => tree.evict_tenant_by_size(tree.total_char_size() - 1),
    }
}

type CharsHeld = BTreeMap<String, usize>;

/// Preserves empty edges via `snapshot()` and credits a node's tenants only when the overlap with
/// `prompt` extends strictly past its parent path, matching `exactness_trees::Reference::matched`.
fn state(tree: &Tree, prompt: &str) -> CharsHeld {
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

fn is_answer(hit: &PrefixMatchResult, states: &[CharsHeld]) -> bool {
    let len = hit.matched_char_count;
    let is_longest = |state: &CharsHeld| state.values().copied().max().unwrap_or(0) == len;
    let holds = |state: &CharsHeld| {
        let mut named = hit.matched_tenants.iter().chain([&hit.tenant]);
        named.all(|id| state.get(id.as_ref()) >= Some(&len))
    };
    let holders_ok = if len == 0 {
        hit.matched_tenants.is_empty()
    } else {
        !hit.matched_tenants.is_empty() && states.iter().any(holds)
    };
    states.iter().any(is_longest) && holders_ok
}

#[test]
fn a_hit_answers_from_states_the_tree_was_in_while_it_ran() {
    let bogus_miss = PrefixMatchResult {
        tenant: tenant("empty"),
        matched_char_count: 0,
        input_char_count: 4,
        matched_tenants: vec![tenant("t0")],
    };
    assert!(!is_answer(&bogus_miss, &[CharsHeld::new()]));

    let (mut wrong, mut met) = (Vec::new(), 0);
    for (made, prompt, changes) in CASES {
        for fused in [false, true] {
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
                let hit = if fused {
                    tree.match_and_insert_with(prompt, |_| None)
                } else {
                    tree.match_prefix_with_counts(prompt)
                };
                if HIT_GAPS.with(|cell| cell.take().1).is_some() {
                    break;
                }
                met += 1;
                assert_eq!(hit.input_char_count, prompt.len());
                if !is_answer(&hit, &states.borrow()) {
                    let len = hit.matched_char_count;
                    wrong.push((changes, fused, gap, len, hit.tenant, hit.matched_tenants));
                }
            }
        }
    }
    assert_eq!(wrong, [], "(changes, fused, gap, length, named, listed)");
    assert_eq!(met, 24, "gaps the changes ran in");
}

#[test]
fn a_hit_goes_no_further_than_somebody_holds() {
    let tree = Tree::new();
    tree.insert_text("abcd", "t0");
    tree.insert_text("abcdefgh", "t1");
    tree.insert_text("abcdefghijkl", "t1");
    // It leaves both emptied nodes in the tree.
    tree.evict_by_tenant(&tenant("t1"), 0);
    let hits = [
        tree.match_prefix_with_counts("abcdefghijkl"),
        tree.match_and_insert_with("abcdefghijkl", |_| None),
    ];
    for hit in hits {
        assert_eq!((hit.matched_char_count, hit.input_char_count), (4, 12));
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t0"), vec![tenant("t0")])
        );
    }
    tree.evict_by_tenant(&tenant("t0"), 0);
    let misses = [
        tree.match_prefix_with_counts("abcdefghijkl"),
        tree.match_and_insert_with("abcdefghijkl", |_| None),
    ];
    for hit in misses {
        assert_eq!((hit.matched_char_count, hit.input_char_count), (0, 12));
        assert!(hit.matched_tenants.is_empty());
    }
}

#[test]
fn a_quiet_fast_path_checks_held_without_child_and_stays_fast() {
    let tree = Tree::new();
    tree.insert_text("abcdefgh", "t0");
    let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let saw_locked = Rc::new(Cell::new(false));
    let (probe_node, flag) = (Arc::clone(&node), Rc::clone(&saw_locked));
    MISSING_CHILD_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(move || {
            flag.set(probe_node.children.try_entry('z').is_none());
        }));
    });
    assert!(Tree::held_without_child(&node, 'z'));
    assert!(
        saw_locked.get(),
        "vacant entry guard must stay held across ownership check"
    );
    tree.insert_text("abcdefghz", "t1");
    assert!(!Tree::held_without_child(&node, 'z'));

    for query in ["abc", "abcdefghx"] {
        for fused in [false, true] {
            FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, Some(Box::new(|| {}))));
            let hit = if fused {
                tree.match_and_insert_with(query, |_| None)
            } else {
                tree.match_prefix_with_counts(query)
            };
            assert!(
                FALLBACK_STEPS.with(|cell| cell.take().1).is_some(),
                "quiescent {query}, fused={fused} must stay on fast path"
            );
            assert!(hit.tenant == tenant("t0") || hit.tenant == tenant("t1"));
        }
    }

    tree.evict_by_tenant(&tenant("t0"), 0);
    tree.evict_by_tenant(&tenant("t1"), 0);
    assert!(!Tree::held_without_child(&node, 'q'));

    // Quiescent fallback must succeed on the first path-locked pass (not exhaust retries into
    // capture) and stop at a partial edge even when that node has a child matching the tail char.
    let fb = Tree::new();
    fb.insert_text("abcd", "t0");
    fb.insert_text("abcdefgh", "t1");
    fb.evict_by_tenant(&tenant("t1"), 0);
    let steps = Rc::new(Cell::new(0usize));
    fn count_steps(steps: Rc<Cell<usize>>) {
        FALLBACK_STEPS.with(|cell| {
            *cell.borrow_mut() = (
                0,
                Some(Box::new(move || {
                    steps.set(steps.get() + 1);
                    count_steps(steps);
                })),
            );
        });
    }
    count_steps(Rc::clone(&steps));
    let hit = fb.match_prefix_with_counts("abcdefgh");
    FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
    assert_eq!((hit.matched_char_count, hit.tenant), (4, tenant("t0")));
    assert_eq!(steps.get(), 2, "single collect_path + lock_path_and_match");

    let part = Tree::new();
    part.insert_text("abx", "t0");
    part.insert_text("abxy", "t1");
    part.evict_by_tenant(&tenant("t0"), 0);
    part.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
    steps.set(0);
    count_steps(Rc::clone(&steps));
    let miss = part.match_prefix_with_counts("aby");
    FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
    assert_eq!(miss.matched_char_count, 0);
    assert!(miss.matched_tenants.is_empty());
    assert_eq!(steps.get(), 1, "partial edge must stop before child 'y'");
}

fn arm_structural_churn(
    tree: Arc<Tree>,
    path: &'static str,
    step_idx: usize,
    retries: Rc<Cell<usize>>,
) {
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            step_idx,
            Some(Box::new(move || {
                let n = retries.get();
                retries.set(n + 1);
                if n < MAX_HIT_RETRIES {
                    tree.insert_text(path, "churn");
                    tree.remove_tenant_all(&tenant("churn"));
                    tree.insert_text(path, "churn");
                    if n + 1 == MAX_HIT_RETRIES {
                        tree.evict_by_tenant(&tenant("churn"), 0);
                    }
                    arm_structural_churn(tree, path, step_idx, retries);
                }
            })),
        );
    });
}

fn arm_all_flickering(tree: Arc<Tree>, retries: Rc<Cell<usize>>) {
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            0,
            Some(Box::new(move || {
                let n = retries.get();
                retries.set(n + 1);
                if n < MAX_HIT_RETRIES {
                    tree.insert_text("ab", "churn");
                    tree.remove_tenant_all(&tenant("churn"));
                    tree.insert_text("ab", "churn");
                    if n + 1 == MAX_HIT_RETRIES {
                        tree.evict_by_tenant(&tenant("churn"), 0);
                    }
                    arm_all_flickering(tree, retries);
                }
            })),
        );
    });
}

#[test]
fn a_fallback_that_loses_its_target_loops_and_stops_under_churn() {
    for fused in [false, true] {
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
        let hit = if fused {
            tree.match_and_insert_with("abcdef", |_| None)
        } else {
            tree.match_prefix_with_counts("abcdef")
        };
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
            // Depth-2 held prefix ("ab" + "cde" = 5) above a structurally churning child ("fgh"):
            // exhausts MAX_HIT_RETRIES path-lock attempts and captures the deepest held prefix.
            for fused in [false, true] {
                let tree = Arc::new(Tree::new());
                tree.insert_text("ab", "t0");
                tree.insert_text("abcde", "t0");
                tree.insert_text("abcdefgh", "churn");
                let nodes = path_nodes(&tree, "abcdefgh");
                *nodes[1].last_tenant.write() = Some(intern_tenant("stale"));
                nodes[2].tenant_last_access_time.clear();
                let retries = Rc::new(Cell::new(0));
                arm_structural_churn(Arc::clone(&tree), "abcdefgh", 2, Rc::clone(&retries));
                let hit = if fused {
                    tree.match_and_insert_with("abcdefgh", |_| Some("t2"))
                } else {
                    tree.match_prefix_with_counts("abcdefgh")
                };
                FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
                assert!(retries.get() >= MAX_HIT_RETRIES, "fused={fused}");
                assert_eq!((hit.matched_char_count, hit.input_char_count), (5, 8));
                assert_eq!(
                    (hit.tenant, hit.matched_tenants),
                    (tenant("t0"), vec![tenant("t0")])
                );
                assert_eq!(
                    nodes[1].last_tenant.read().clone().map(TenantId::from),
                    Some(tenant("t0"))
                );
                if fused {
                    assert_eq!(tree.prefix_match_tenant("abcdefgh", "t2"), "abcdefgh");
                }
            }

            // Partial edge during final capture pass: returns partial length and does not stamp.
            {
                let tree = Arc::new(Tree::new());
                tree.insert_text("ab", "t0");
                tree.insert_text("abcdef", "churn");
                let nodes = path_nodes(&tree, "abcdef");
                nodes[1].tenant_last_access_time.clear();
                let retries = Rc::new(Cell::new(0));
                arm_structural_churn(Arc::clone(&tree), "abcdef", 1, Rc::clone(&retries));
                let hit = tree.match_prefix_with_counts("abcd");
                FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
                assert!(retries.get() >= MAX_HIT_RETRIES);
                assert_eq!((hit.matched_char_count, hit.input_char_count), (2, 4));
                assert_eq!(hit.tenant, tenant("t0"));

                // Held partial edge during final capture pass: captures partial match without
                // stamping its unused suffix.
                for _ in 0..16 {
                    let tree = Arc::new(Tree::new());
                    tree.insert_text("ab", "t0");
                    tree.insert_text("abcdef", "churn");
                    let nodes = path_nodes(&tree, "abcdef");
                    nodes[1].tenant_last_access_time.clear();
                    let retries = Rc::new(Cell::new(0));
                    fn arm_held_partial(tree: Arc<Tree>, retries: Rc<Cell<usize>>) {
                        FALLBACK_STEPS.with(|cell| {
                            *cell.borrow_mut() = (
                                1,
                                Some(Box::new(move || {
                                    let n = retries.get();
                                    retries.set(n + 1);
                                    if n < MAX_HIT_RETRIES {
                                        tree.insert_text("abcdef", "churn");
                                        tree.remove_tenant_all(&tenant("churn"));
                                        tree.insert_text("abcdef", "churn");
                                        if n + 1 == MAX_HIT_RETRIES {
                                            let leaf = path_nodes(&tree, "abcdef")[1].clone();
                                            leaf.tenant_last_access_time
                                                .insert(intern_tenant("churn"), 1);
                                        }
                                        arm_held_partial(tree, retries);
                                    }
                                })),
                            );
                        });
                    }
                    arm_held_partial(Arc::clone(&tree), Rc::clone(&retries));
                    let hit = tree.match_prefix_with_counts("abcd");
                    FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
                    assert!(retries.get() >= MAX_HIT_RETRIES);
                    assert_eq!((hit.matched_char_count, hit.input_char_count), (4, 4));
                    assert_eq!(hit.tenant, tenant("churn"));
                    let leaf = path_nodes(&tree, "abcdef")[1].clone();
                    assert_eq!(leaf.tenant_last_access_time.get("churn"), Some(1));
                }
            }

            // All-flickering path exhausts retries and falls through to root_miss.
            {
                let tree = Arc::new(Tree::new());
                tree.insert_text("zz", "t0");
                tree.insert_text("ab", "churn");
                let nodes = path_nodes(&tree, "ab");
                nodes[0].tenant_last_access_time.clear();
                let retries = Rc::new(Cell::new(0));
                arm_all_flickering(Arc::clone(&tree), Rc::clone(&retries));
                let hit = tree.match_prefix_with_counts("ab");
                FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
                assert!(retries.get() >= MAX_HIT_RETRIES);
                assert_eq!((hit.matched_char_count, hit.input_char_count), (0, 2));
                assert!(hit.matched_tenants.is_empty());
                assert_eq!(hit.tenant, tenant("t0"));
            }
        })
        .expect("spawn");
    handle.join().expect("churn thread");

    // Real 2-thread alternating "a" / "ab" ownership handoff (KZP8F): simultaneous path-tenant
    // read guards never see both empty.
    let tree = Arc::new(Tree::new());
    tree.insert_text("a", "t1");
    tree.insert_text("ab", "t1");
    tree.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
    let stop = Arc::new(AtomicBool::new(false));
    let (writer_tree, writer_stop) = (Arc::clone(&tree), Arc::clone(&stop));
    let writer = thread::spawn(move || {
        let t1 = tenant("t1");
        while !writer_stop.load(Ordering::Relaxed) {
            writer_tree.insert_text("a", "t1");
            writer_tree.evict_by_tenant(&t1, NODE_WEIGHT + 1);
            writer_tree.insert_text("ab", "t1");
            writer_tree.evict_by_tenant(&t1, NODE_WEIGHT + 1);
        }
    });
    for i in 0..2_000usize {
        let hit = if i.is_multiple_of(2) {
            tree.match_prefix_with_counts("ab")
        } else {
            tree.match_and_insert_with("ab", |_| None)
        };
        assert!(
            hit.matched_char_count == 1 || hit.matched_char_count == 2,
            "handoff must never produce a miss: {hit:?}"
        );
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t1"), vec![tenant("t1")])
        );
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().expect("writer thread");
}

#[test]
fn a_partial_match_on_an_unowned_edge_does_not_turn_into_a_shorter_hit() {
    let mut met = 0;
    for fused in [false, true] {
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
            let hit = if fused {
                tree.match_and_insert_with("aby", |_| None)
            } else {
                tree.match_prefix_with_counts("aby")
            };
            if HIT_GAPS.with(|cell| cell.take().1).is_some() {
                break;
            }
            met += 1;
            assert!(
                is_answer(&hit, &states.borrow()),
                "fused={fused}, gap={gap}, hit={hit:?}"
            );
            assert_ne!(hit.matched_char_count, 2, "must not invent bogus length 2");
        }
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
        let hit = if fused {
            tree.match_and_insert_with("aby", |_| None)
        } else {
            tree.match_prefix_with_counts("aby")
        };
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_char_count, 3, "fused={fused}");
    }
    assert_eq!(met, 3, "all reached gaps fired on lookup and fused paths");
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
    for fused in [false, true] {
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
            let hit = if fused {
                tree.match_and_insert_with("ab", |_| None)
            } else {
                tree.match_prefix_with_counts("ab")
            };
            if HIT_GAPS.with(|cell| cell.take().1).is_some() {
                break;
            }
            met += 1;
            assert!(
                is_answer(&hit, &states.borrow()),
                "fused={fused}, gap={gap}, hit={hit:?}"
            );
            assert_ne!(hit.matched_char_count, 1, "must not invent bogus length 1");
        }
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
        let hit = if fused {
            tree.match_and_insert_with("ab", |_| None)
        } else {
            tree.match_prefix_with_counts("ab")
        };
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_char_count, 2, "fused={fused}");
        assert_eq!(hit.tenant, tenant("t1"));
    }
    assert_eq!(met, 3, "all reached gaps fired on lookup and fused paths");
}

#[test]
fn a_missing_child_check_holds_the_vacant_entry_across_ownership() {
    // Reproduces the no-merge race (Kfvvk): t0's "ab" insert pauses at on_extend_publish(true),
    // evict_by_tenant empties "a", lookup misses 'b' and enters held_without_child while t0 and t1
    // link/detach 'b' and t2 attaches "a". Longest match moves 0 -> 2 -> 0 -> 2, never 1.
    for fused in [false, true] {
        let tree = Arc::new(Tree::new());
        tree.insert_text("a", "t0");

        let (a_paused_tx, a_paused_rx) = mpsc::channel();
        let (a_go_tx, a_go_rx) = mpsc::channel();
        let ta_tree = Arc::clone(&tree);
        let ta = thread::spawn(move || {
            BEFORE_EXTEND_PUBLISH_HOOK.with(|c| {
                *c.borrow_mut() = Some(Box::new(move || {
                    a_paused_tx.send(()).unwrap();
                    a_go_rx.recv().unwrap();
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
        let a_node = Arc::clone(tree.root.children.get(&'a').unwrap().value());

        let (t1_tree, s1, tb_slot1) = (Arc::clone(&tree), Rc::clone(&states), Rc::clone(&tb_slot));
        let (t2_tree, s2) = (Arc::clone(&tree), Rc::clone(&states));
        let probe_a = Arc::clone(&a_node);
        let saw_vacant_lock = Rc::new(Cell::new(false));
        let saw_lock_flag = Rc::clone(&saw_vacant_lock);

        // If 'b' is still vacant when held_without_child runs, the shard lock must keep writers
        // out of 'b' (try_entry returns None) while ownership is read.
        MISSING_CHILD_HOOK.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(move || {
                saw_lock_flag.set(probe_a.children.try_entry('b').is_none());
            }));
        });

        // Fire the paused-insert handoff at the first fallback step (after held_without_child
        // rejected empty "a") and also verify direct held_without_child rejects once 'b' is linked.
        FALLBACK_STEPS.with(|cell| {
            *cell.borrow_mut() = (
                0,
                Some(Box::new(move || {
                    a_go_tx.send(()).unwrap();
                    ta.join().unwrap();
                    s1.borrow_mut().push(state(&t1_tree, "ab"));
                    let tb_tree = Arc::clone(&t1_tree);
                    let tb = thread::spawn(move || {
                        BEFORE_EXTEND_PUBLISH_HOOK.with(|c| {
                            *c.borrow_mut() = Some(Box::new(move || {
                                b_paused_tx.send(()).unwrap();
                                b_go_rx.recv().unwrap();
                            }));
                        });
                        tb_tree.insert_text("ab", "t1");
                    });
                    b_paused_rx.recv().unwrap();
                    *tb_slot1.borrow_mut() = Some(tb);
                    s1.borrow_mut().push(state(&t1_tree, "ab"));
                    assert!(!Tree::held_without_child(&a_node, 'b'));
                    t1_tree.evict_by_tenant(&tenant("t1"), 0);
                    s1.borrow_mut().push(state(&t1_tree, "ab"));
                    t1_tree.evict_tenant_by_size(0);
                    s1.borrow_mut().push(state(&t1_tree, "ab"));
                    assert!(!Tree::held_without_child(&a_node, 'b'));
                    b_go_tx.send(()).unwrap();
                    if let Some(tb) = tb_slot.borrow_mut().take() {
                        tb.join().unwrap();
                    }
                    s2.borrow_mut().push(state(&t2_tree, "ab"));
                    t2_tree.insert_text("a", "t2");
                    s2.borrow_mut().push(state(&t2_tree, "ab"));
                })),
            );
        });

        let hit = if fused {
            tree.match_and_insert_with("ab", |_| None)
        } else {
            tree.match_prefix_with_counts("ab")
        };
        assert!(MISSING_CHILD_HOOK.with(|c| c.borrow_mut().take()).is_none());
        assert!(FALLBACK_STEPS.with(|c| c.take().1).is_none());
        assert!(saw_vacant_lock.get(), "fused={fused}");
        assert!(
            is_answer(&hit, &states.borrow()),
            "fused={fused}, hit={hit:?}"
        );
        assert_eq!(hit.matched_char_count, 2, "fused={fused}");
    }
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

    // Whole-tree eviction is held open on `release_rx` with its MutationGuard active.
    // Both fallback hits and unrelated match_and_insert calls must return without waiting for it.
    let t0 = Instant::now();
    let hit_lookup = tree.match_prefix_with_counts("hot/prefix/tail");
    let hit_fused = tree.match_and_insert_with("hot/prefix/tail", |_| None);
    let unrelated = tree.match_and_insert("unrelated/req", "keep");
    let elapsed = t0.elapsed();

    // Release only AFTER all hits have returned.
    release_tx.send(()).unwrap();
    ev.join().unwrap();

    assert!(
        elapsed < Duration::from_secs(1),
        "hits stalled while whole-tree pass was held open: {elapsed:?}"
    );
    for hit in [hit_lookup, hit_fused] {
        assert_eq!(hit.matched_char_count, 10);
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("keep"), vec![tenant("keep")])
        );
    }
    assert_eq!(unrelated.input_char_count, "unrelated/req".len());
}

#[test]
fn a_fallback_revalidates_every_skipped_empty_node_and_keeps_deeper_partial_hits() {
    for (handoff_ab, expected_len) in [(false, 3), (true, 2)] {
        for fused in [false, true] {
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
            let hit = if fused {
                tree.match_and_insert_with("abcde", |_| None)
            } else {
                tree.match_prefix_with_counts("abcde")
            };
            assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
            assert_eq!(
                (hit.matched_char_count, hit.input_char_count),
                (expected_len, 5),
                "handoff_ab={handoff_ab}, fused={fused}"
            );
            assert_eq!(
                (hit.tenant, hit.matched_tenants),
                (tenant("t1"), vec![tenant("t1")])
            );
        }
    }

    for fused in [false, true] {
        // Run 16 times so the 1-in-8 sampled stamp would always fire if `ends_inside` were wrong.
        for _ in 0..16 {
            let tree = Arc::new(Tree::new());
            tree.insert_text("ab", "t0");
            tree.insert_text("abcd", "t1");
            tree.insert_text("abcdefgh", "t1");
            tree.evict_by_tenant(&tenant("t1"), 0);
            let nodes = path_nodes(&tree, "abcdefgh");
            let leaf = Arc::clone(&nodes[2]);
            let before_stamp = 1u64;
            FALLBACK_STEPS.with(|step| {
                *step.borrow_mut() = (
                    1,
                    Some(Box::new(move || {
                        leaf.tenant_last_access_time
                            .insert(intern_tenant("t2"), before_stamp);
                    })),
                );
            });
            let hit = if fused {
                tree.match_and_insert_with("abcdefzz", |_| None)
            } else {
                tree.match_prefix_with_counts("abcdefzz")
            };
            assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
            assert_eq!((hit.matched_char_count, hit.input_char_count), (6, 8));
            assert_eq!(
                (hit.tenant, hit.matched_tenants),
                (tenant("t2"), vec![tenant("t2")])
            );
            // Partial match on deepest held node must not be stamped.
            assert_eq!(
                nodes[2].tenant_last_access_time.get("t2"),
                Some(before_stamp)
            );
        }
    }
}

#[test]
fn a_fallback_retries_when_a_visited_node_is_split_or_repopulated() {
    for fused in [false, true] {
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
        let hit = if fused {
            tree.match_and_insert_with("abcdefgh", |_| None)
        } else {
            tree.match_prefix_with_counts("abcdefgh")
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
        assert_eq!((hit.matched_char_count, hit.input_char_count), (3, 8));
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t2"), vec![tenant("t2")])
        );
    }

    for (inserted, expected_len) in [("abcd", 4), ("abcxy", 3)] {
        for fused in [false, true] {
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
            let hit = if fused {
                tree.match_and_insert_with("abcdef", |_| None)
            } else {
                tree.match_prefix_with_counts("abcdef")
            };
            assert!(FALLBACK_STEPS.with(|cell| cell.take().1).is_none());
            assert_eq!(
                (hit.matched_char_count, hit.input_char_count),
                (expected_len, 6),
                "{inserted}, fused={fused}"
            );
            assert_eq!(
                (hit.tenant, hit.matched_tenants),
                (tenant("t2"), vec![tenant("t2")])
            );
        }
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
    let before = stamp();
    // A hit stamps the node it ends on once in a few times.
    let is_used = (0..1_024).any(|_| {
        assert_eq!(
            tree.match_prefix_with_counts("abcdef").matched_char_count,
            4
        );
        stamp() > before
    });
    assert!(is_used, "the hits on the node left no stamp");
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
