//! A hit's length is the longest match of some moment of the call, and at some moment of the call
//! all the tenants it lists and the one it names held that much.

use std::{collections::BTreeMap, rc::Rc};

use super::*;

thread_local! {
    /// In which gap of a hit to run what, counted from 0.
    static HIT_GAPS: RefCell<(usize, Option<TestHook>)> = const { RefCell::new((0, None)) };
    static FALLBACK_STEPS: RefCell<(usize, Option<TestHook>)> = const { RefCell::new((0, None)) };
    static FORBID_FALLBACK: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn without_fallback(f: impl FnOnce()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FORBID_FALLBACK.with(|flag| flag.set(false));
        }
    }
    FORBID_FALLBACK.with(|flag| flag.set(true));
    let _reset = Reset;
    f();
}

pub(in crate::string_tree) fn on_fallback_enter() {
    assert!(
        !FORBID_FALLBACK.with(Cell::get),
        "fallback cannot quiesce while this thread holds a mutation"
    );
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

fn state(tree: &Tree, prompt: &str) -> CharsHeld {
    let mut held = CharsHeld::new();
    for (path, tenants) in tree.iter_entries() {
        let pairs = path.chars().zip(prompt.chars());
        let shared = pairs.take_while(|(a, b)| a == b).count();
        for (tenant, _) in tenants {
            let most = held.entry(tenant.to_string()).or_default();
            *most = shared.max(*most);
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
    let is_held = !hit.matched_tenants.is_empty() && states.iter().any(holds);
    states.iter().any(is_longest) && is_held == (len > 0)
}

#[test]
fn a_hit_answers_from_states_the_tree_was_in_while_it_ran() {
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
    let m0 = tree.merge_epoch.load(Ordering::Acquire);
    let node = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    assert_eq!(tree.held_without_child(&node, 'z'), Some(m0));
    tree.active_merges.fetch_add(1, Ordering::AcqRel);
    assert!(tree.held_without_child(&node, 'z').is_none());
    tree.active_merges.fetch_sub(1, Ordering::AcqRel);
    tree.insert_text("abcdefghz", "t1");
    assert!(tree.held_without_child(&node, 'z').is_none());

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
}

fn arm_quiesce_handoff(tree: Arc<Tree>, retries: Rc<Cell<usize>>, saw_quiesced: Rc<Cell<usize>>) {
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            2,
            Some(Box::new(move || {
                if tree.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0 {
                    saw_quiesced.set(retries.get());
                    return;
                }
                let n = retries.get();
                retries.set(n + 1);
                let next = if n.is_multiple_of(2) { "a" } else { "ab" };
                tree.insert_text(next, "t1");
                tree.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
                arm_quiesce_handoff(tree, retries, saw_quiesced);
            })),
        );
    });
}

fn arm_quiesce_root_miss(tree: Arc<Tree>, retries: Rc<Cell<usize>>, saw_quiesced: Rc<Cell<usize>>) {
    FALLBACK_STEPS.with(|cell| {
        *cell.borrow_mut() = (
            0,
            Some(Box::new(move || {
                if tree.quiesce.quiesce_waiters.load(Ordering::Acquire) > 0 {
                    saw_quiesced.set(retries.get());
                    return;
                }
                retries.set(retries.get() + 1);
                tree.insert_text("zz", "t0");
                arm_quiesce_root_miss(tree, retries, saw_quiesced);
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
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                3,
                Some(Box::new(move || inside.remove_tenant_all(&tenant("t1")))),
            );
        });
        let hit = if fused {
            tree.match_and_insert_with("abcdef", |_| None)
        } else {
            tree.match_prefix_with_counts("abcdef")
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!((hit.matched_char_count, hit.input_char_count), (2, 6));
        assert_eq!(
            (hit.tenant, hit.matched_tenants),
            (tenant("t0"), vec![tenant("t0")])
        );
    }

    let handle = thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(|| {
            for fused in [false, true] {
                let tree = Arc::new(Tree::new());
                tree.insert_text("a", "t1");
                tree.insert_text("ab", "t1");
                tree.insert_text("abc", "t1");
                tree.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
                tree.insert_text("ab", "t1");
                tree.evict_by_tenant(&tenant("t1"), NODE_WEIGHT + 1);
                let (retries, saw_quiesced) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
                arm_quiesce_handoff(
                    Arc::clone(&tree),
                    Rc::clone(&retries),
                    Rc::clone(&saw_quiesced),
                );
                let hit = if fused {
                    tree.match_and_insert_with("abc", |_| Some("t2"))
                } else {
                    tree.match_prefix_with_counts("abc")
                };
                FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
                assert_eq!(retries.get(), MAX_HIT_RETRIES, "fused={fused}");
                assert_eq!(saw_quiesced.get(), MAX_HIT_RETRIES, "fused={fused}");
                assert!(
                    hit.matched_char_count == 1 || hit.matched_char_count == 2,
                    "fused={fused}, hit={hit:?}"
                );
                assert_eq!(
                    (hit.tenant, hit.matched_tenants),
                    (tenant("t1"), vec![tenant("t1")])
                );
                if fused {
                    assert_eq!(tree.prefix_match_tenant("abc", "t2"), "abc");
                }
            }

            let tree = Arc::new(Tree::new());
            tree.insert_text("zz", "t0");
            tree.insert_text("ab", "t1");
            tree.evict_by_tenant(&tenant("t1"), 0);
            let (retries, saw_quiesced) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
            arm_quiesce_root_miss(
                Arc::clone(&tree),
                Rc::clone(&retries),
                Rc::clone(&saw_quiesced),
            );
            let hit = tree.match_prefix_with_counts("ab");
            FALLBACK_STEPS.with(|cell| *cell.borrow_mut() = (0, None));
            assert_eq!(retries.get(), MAX_HIT_RETRIES);
            assert_eq!(saw_quiesced.get(), MAX_HIT_RETRIES);
            assert_eq!((hit.matched_char_count, hit.input_char_count), (0, 2));
            assert!(hit.matched_tenants.is_empty());
            assert!(
                hit.tenant == tenant("t0") || hit.tenant == tenant("t1"),
                "root tenant expected, got {}",
                hit.tenant
            );
        })
        .expect("spawn");
    handle.join().expect("churn thread");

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
            assert_eq!(hit.matched_char_count, 3, "fused={fused}, gap={gap}");
        }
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
            assert_eq!(hit.matched_char_count, 2, "fused={fused}, gap={gap}");
            assert_eq!(hit.tenant, tenant("t1"));
        }
    }
    assert_eq!(met, 3, "all reached gaps fired on lookup and fused paths");

    for fused in [false, true] {
        let tree = Arc::new(Tree::new());
        tree.insert_text("a", "t0");
        let (inside, src) = (Arc::clone(&tree), Arc::clone(&peer));
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (1, Some(Box::new(move || inside.merge_tree(&src))));
        });
        let hit = if fused {
            tree.match_and_insert_with("ab", |_| None)
        } else {
            tree.match_prefix_with_counts("ab")
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!((hit.matched_char_count, hit.input_char_count), (2, 2));
        assert_eq!(hit.tenant, tenant("t1"));
    }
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
                        assert_eq!(inside.quiesce.quiesce_waiters.load(Ordering::Relaxed), 0);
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
        let tree = Arc::new(Tree::new());
        tree.insert_text("ab", "t0");
        tree.insert_text("abcd", "t1");
        tree.insert_text("abcdefgh", "t1");
        tree.evict_by_tenant(&tenant("t1"), 0);
        let nodes = path_nodes(&tree, "abcdefgh");
        let leaf = Arc::clone(&nodes[2]);
        FALLBACK_STEPS.with(|step| {
            *step.borrow_mut() = (
                1,
                Some(Box::new(move || {
                    leaf.tenant_last_access_time.insert(intern_tenant("t2"), 1);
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
                                assert_eq!(
                                    inside2.quiesce.quiesce_waiters.load(Ordering::Relaxed),
                                    0
                                );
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
                        assert_eq!(inside.quiesce.quiesce_waiters.load(Ordering::Relaxed), 0);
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
