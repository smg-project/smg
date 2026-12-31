//! A hit's length is the longest match of some moment of the call, and at some moment of the call
//! all the tenants it lists and the one it names held that much.

use std::{collections::BTreeMap, rc::Rc};

use super::*;

type HitHook = Box<dyn FnOnce(&Node)>;

thread_local! {
    /// In which gap of a hit to run what, counted from 0.
    static HIT_GAPS: RefCell<(usize, Option<HitHook>)> = const { RefCell::new((0, None)) };
}

pub(in crate::token_tree) fn on_hit_gap(node: &Node) {
    let hook = HIT_GAPS.with(|cell| {
        let (gap, hook) = &mut *cell.borrow_mut();
        let is_here = *gap == 0;
        *gap = gap.saturating_sub(1);
        hook.take_if(|_| is_here)
    });
    if let Some(hook) = hook {
        hook(node);
    }
}

/// The changes that make the tree, the prompt, and the changes inside the hit. `+` inserts for a
/// tenant, `-` removes one, `<` evicts one down to that many pages; a letter stands for a page.
const CASES: [(&str, &str, &str); 6] = [
    ("+t0:abcd +t0:abcdefgh", "abcdefgh", "+t1:abcdefxy -t0"),
    ("+t0:abcdefgh", "abc", "+t0:abcxy <t0:abcxy"),
    ("+t0:abcdefgh +t1:abcd", "abcdefgh", "-t0"),
    ("+t0:abcd +t1:abcdefgh", "abcdefgh", "-t1"),
    ("+t0:abcdefgh", "abcdefgh", "+t1:abcdefgh -t0"),
    ("+t0:abcdefgh", "abcdefgh", "-t0"),
];

fn pages(text: &str) -> Vec<TokenId> {
    let page = |c| (0..PAGE_SIZE as u32).map(move |i| u32::from(c) * PAGE_SIZE as u32 + i);
    text.chars().flat_map(page).collect()
}

fn apply(tree: &TokenTree, change: &str) {
    let (op, rest) = change.split_at(1);
    let (id, path) = rest.split_once(':').unwrap_or((rest, ""));
    match op {
        "+" => tree.insert_tokens(&pages(path), id),
        "-" => tree.remove_tenant_all(&tenant(id)),
        _ => tree.evict_tenant(&tenant(id), pages(path).len()),
    }
}

type PagesHeld = BTreeMap<String, usize>;

fn state(tree: &TokenTree, prompt: &[TokenId]) -> PagesHeld {
    let mut held = PagesHeld::new();
    for (path, tenants) in tree.iter_entries() {
        let shared = path.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        for (tenant, _) in tenants {
            let most = held.entry(tenant.to_string()).or_default();
            *most = (shared / PAGE_SIZE).max(*most);
        }
    }
    held
}

fn is_answer(hit: &PrefixMatchResult, states: &[PagesHeld]) -> bool {
    let len = hit.matched_token_count / PAGE_SIZE;
    let is_longest = |state: &PagesHeld| state.values().copied().max().unwrap_or(0) == len;
    let holds = |state: &PagesHeld| {
        let mut named = hit.matched_tenants.iter().chain([&hit.tenant]);
        named.all(|id| state.get(id.as_ref()) >= Some(&len))
    };
    let is_held = !hit.matched_tenants.is_empty() && states.iter().any(holds);
    states.iter().any(is_longest) && is_held == (len > 0)
}

fn split_target(tree: &TokenTree, changes: &str) -> Option<NodeRef> {
    let (_, path) = changes
        .split(' ')
        .find(|change| change.starts_with('+') && change.contains("xy"))?
        .split_once(':')?;
    let tokens = pages(path);
    let mut rem = tokens.as_slice();
    let mut curr = Arc::clone(&tree.root);
    while rem.len() >= PAGE_SIZE {
        let key = page_key_of(rem, PAGE_SIZE);
        let child = Arc::clone(curr.children.get(&key)?.value());
        let len = {
            let guard = child.tokens.read();
            let shared = common_page_prefix(rem, &guard, PAGE_SIZE);
            if shared < guard.len() {
                drop(guard);
                return Some(child);
            }
            shared
        };
        rem = &rem[len..];
        curr = child;
    }
    None
}

#[test]
fn a_hit_answers_from_states_the_tree_was_in_while_it_ran() {
    let (mut wrong, mut met, mut kept_out) = (Vec::new(), 0, 0);
    for (made, text, changes) in CASES {
        let mut prompt = pages(text);
        // A part of a page counts as input and no more.
        prompt.push(0);
        for fused in [false, true] {
            for gap in 0.. {
                let tree = Arc::new(TokenTree::new());
                made.split(' ').for_each(|change| apply(&tree, change));
                let target = split_target(&tree, changes);
                let states = Rc::new(RefCell::new(vec![state(&tree, &prompt)]));
                let ran = Rc::new(Cell::new(None));
                let (inside, seen, did) = (Arc::clone(&tree), Rc::clone(&states), Rc::clone(&ran));
                let of = prompt.clone();
                HIT_GAPS.with(|cell| {
                    *cell.borrow_mut() = (
                        gap,
                        Some(Box::new(move |_: &Node| {
                            // Where the hit holds the edge to be split, that split has to wait.
                            let is_out = target
                                .as_ref()
                                .is_some_and(|node| node.tokens.try_write().is_none());
                            did.set(Some(!is_out));
                            for change in changes.split(' ').filter(|_| !is_out) {
                                apply(&inside, change);
                                seen.borrow_mut().push(state(&inside, &of));
                            }
                        })),
                    );
                });
                let hit = if fused {
                    tree.match_and_insert_with(&prompt, |_| None)
                } else {
                    tree.match_prefix_with_counts(&prompt)
                };
                HIT_GAPS.with(|cell| *cell.borrow_mut() = (0, None));
                match ran.get() {
                    None => break,
                    Some(true) => met += 1,
                    Some(false) => kept_out += 1,
                }
                assert_eq!(hit.input_token_count, prompt.len());
                if !is_answer(&hit, &RefCell::borrow(&states)) {
                    let len = hit.matched_token_count / PAGE_SIZE;
                    wrong.push((changes, fused, gap, len, hit.tenant, hit.matched_tenants));
                }
            }
        }
    }
    assert_eq!(wrong, [], "(changes, fused, gap, length, named, listed)");
    assert_eq!(
        (met, kept_out),
        (26, 4),
        "gaps the changes ran in, and were kept out of"
    );
}

#[test]
fn a_hit_goes_no_further_than_a_node_that_nobody_holds() {
    let tree = TokenTree::new();
    for text in ["ab", "abcd", "abcdef"] {
        tree.insert_tokens(&pages(text), "t0");
    }
    let below = |node: &NodeRef| Arc::clone(node.children.iter().next().unwrap().value());
    let between = below(&below(&tree.root));
    between.tenant_last_access_time.clear();
    for query in ["abcdef", "abcde"] {
        let prompt = pages(query);
        let hits = [
            tree.match_prefix_with_counts(&prompt),
            tree.match_and_insert_with(&prompt, |_| None),
        ];
        for hit in hits {
            assert_eq!(hit.matched_token_count, 2 * PAGE_SIZE, "{query}");
            assert_eq!(hit.matched_tenants, [tenant("t0")], "{query}");
        }
    }
}

#[test]
fn a_hit_stamps_a_replacement_tenant_only_on_a_full_edge() {
    for (stored, query, is_partial) in [("abcd", "abcd", false), ("abcdefgh", "abc", true)] {
        for fused in [false, true] {
            let tree = Arc::new(TokenTree::new());
            for id in ["t0", "t1"] {
                tree.insert_tokens(&pages(stored), id);
            }
            let prompt = pages(query);
            let first = tree.match_prefix_with_counts(&prompt).tenant;
            let other = if first.as_ref() == "t0" { "t1" } else { "t0" };
            let node = Arc::clone(tree.root.children.iter().next().unwrap().value());
            let before = node.tenant_last_access_time.get(other).unwrap();
            let _ = next_timestamp();
            let (inside, drop_id) = (Arc::clone(&tree), Arc::clone(&first));
            HIT_GAPS.with(|cell| {
                *cell.borrow_mut() = (
                    1,
                    Some(Box::new(move |_| inside.remove_tenant_all(&drop_id))),
                );
            });
            let hit = if fused {
                tree.match_and_insert_with(&prompt, |_| None)
            } else {
                tree.match_prefix_with_counts(&prompt)
            };
            assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
            assert_eq!(hit.tenant.as_ref(), other);
            let after = node.tenant_last_access_time.get(other).unwrap();
            assert_eq!(after > before, !is_partial, "{query}, fused={fused}");
        }
    }
}

fn arm_churn(
    n1: NodeRef,
    n2: NodeRef,
    key: TenantKey,
    saw_touch: Rc<Cell<bool>>,
    retries: Rc<Cell<usize>>,
) {
    HIT_GAPS.with(|cell| {
        *cell.borrow_mut() = (
            0,
            Some(Box::new(move |node: &Node| {
                if std::ptr::eq(node, Arc::as_ptr(&n1)) {
                    n2.tenant_last_access_time.insert(key.clone(), 1);
                } else if saw_touch.replace(true) {
                    saw_touch.set(false);
                    retries.set(retries.get() + 1);
                    n2.tenant_last_access_time.clear();
                }
                arm_churn(n1, n2, key, saw_touch, retries);
            })),
        );
    });
}

#[test]
fn a_retry_keeps_lfu_counts_and_stops_under_churn() {
    let below = |node: &NodeRef| Arc::clone(node.children.iter().next().unwrap().value());
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        for (path, id) in [("ab", "t0"), ("ab", "t1"), ("abcd", "t0")] {
            tree.insert_tokens(&pages(path), id);
        }
        let n1 = below(&tree.root);
        let hits_before = n1.hit_count.load(Ordering::Relaxed);
        let inside = Arc::clone(&tree);
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                2,
                Some(Box::new(move |_| inside.remove_tenant_all(&tenant("t0")))),
            );
        });
        let recorded = Cell::new(false);
        let hit = if fused {
            tree.match_and_insert_inner(&pages("abcd"), None, &mut |_| Some("t1"), || {
                recorded.set(true);
            })
        } else {
            tree.match_prefix_with_counts(&pages("abcd"))
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(hit.tenant, tenant("t1"));
        let expected = hits_before + if fused { 2 } else { 1 };
        assert_eq!(
            n1.hit_count.load(Ordering::Relaxed),
            expected,
            "fused={fused}"
        );
        assert_eq!(recorded.get(), fused);
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pages("a"), "t0");
        let inside = Arc::clone(&tree);
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                1,
                Some(Box::new(move |_| {
                    inside.remove_tenant_all(&tenant("t0"));
                    inside.insert_tokens(&pages("ab"), "t1");
                })),
            );
        });
        let hit = if fused {
            tree.match_and_insert_with(&pages("ab"), |_| None)
        } else {
            tree.match_prefix_with_counts(&pages("ab"))
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(hit.tenant, tenant("t1"));
        let fresh = below(&tree.root);
        assert_eq!(fresh.hit_count.load(Ordering::Relaxed), 2, "fused={fused}");
    }

    let handle = thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(move || {
            for fused in [false, true] {
                let tree = TokenTree::new();
                tree.insert_tokens(&pages("ab"), "t0");
                tree.insert_tokens(&pages("abcd"), "t0");
                let n1 = below(&tree.root);
                let n2 = below(&n1);
                let retries = Rc::new(Cell::new(0));
                arm_churn(
                    Arc::clone(&n1),
                    n2,
                    intern_tenant("t0"),
                    Rc::new(Cell::new(false)),
                    Rc::clone(&retries),
                );
                let prompt = pages("abcd");
                let hit = if fused {
                    tree.match_and_insert_with(&prompt, |_| Some("t2"))
                } else {
                    tree.match_prefix_with_counts(&prompt)
                };
                HIT_GAPS.with(|cell| *cell.borrow_mut() = (0, None));
                assert_eq!(retries.get(), 2 + MAX_HIT_RETRIES, "fused={fused}");
                assert_eq!(hit.matched_token_count, 2 * PAGE_SIZE);
                assert_eq!(hit.input_token_count, prompt.len());
                assert_eq!(
                    (hit.tenant, hit.matched_tenants),
                    (tenant("t0"), vec![tenant("t0")])
                );
                assert_eq!(n1.hit_count.load(Ordering::Relaxed), 0);
                if fused {
                    assert_eq!(tree.tenant_token_size(&tenant("t2")), prompt.len());
                }
            }

            let tree = TokenTree::new();
            tree.insert_tokens(&pages("ab"), "t0");
            let n1 = below(&tree.root);
            let retries = Rc::new(Cell::new(0));
            fn arm_single(
                n1: NodeRef,
                key: TenantKey,
                saw_touch: Rc<Cell<bool>>,
                retries: Rc<Cell<usize>>,
            ) {
                HIT_GAPS.with(|cell| {
                    *cell.borrow_mut() = (
                        0,
                        Some(Box::new(move |_: &Node| {
                            if saw_touch.replace(true) {
                                saw_touch.set(false);
                                retries.set(retries.get() + 1);
                                n1.tenant_last_access_time.clear();
                            } else {
                                n1.tenant_last_access_time.insert(key.clone(), 1);
                            }
                            arm_single(n1, key, saw_touch, retries);
                        })),
                    );
                });
            }
            arm_single(
                n1,
                intern_tenant("t0"),
                Rc::new(Cell::new(false)),
                Rc::clone(&retries),
            );
            let hit = tree.match_prefix_with_counts(&pages("ab"));
            HIT_GAPS.with(|cell| *cell.borrow_mut() = (0, None));
            assert_eq!(retries.get(), 2 + MAX_HIT_RETRIES);
            assert_eq!(hit.matched_token_count, 0);
            assert_eq!(hit.tenant, tenant("empty"));
            assert!(hit.matched_tenants.is_empty());
        })
        .expect("spawn");
    handle.join().expect("churn thread");
}

#[test]
fn a_retry_under_lfu_does_not_double_credit_detached_ancestors_or_splits() {
    let below = |node: &NodeRef| Arc::clone(node.children.iter().next().unwrap().value());

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        for (path, id) in [("ab", "t0"), ("ab", "t1"), ("abcd", "t0"), ("abcdef", "t0")] {
            tree.insert_tokens(&pages(path), id);
        }
        let n1 = below(&tree.root);
        let hits_before = n1.hit_count.load(Ordering::Relaxed);
        let inside = Arc::clone(&tree);
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                3,
                Some(Box::new(move |_| inside.remove_tenant_all(&tenant("t0")))),
            );
        });
        let hit = if fused {
            tree.match_and_insert_with(&pages("abcdef"), |_| None)
        } else {
            tree.match_prefix_with_counts(&pages("abcdef"))
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_token_count, 2 * PAGE_SIZE);
        assert_eq!(hit.tenant, tenant("t1"));
        assert_eq!(
            n1.hit_count.load(Ordering::Relaxed),
            hits_before + 1,
            "multi-node detach, fused={fused}"
        );
    }

    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        for (path, id) in [("abcd", "t0"), ("abcd", "t1"), ("abcdef", "t0")] {
            tree.insert_tokens(&pages(path), id);
        }
        let n1 = below(&tree.root);
        let n2 = below(&n1);
        let hits_before = n1.hit_count.load(Ordering::Relaxed);
        let (inside, n2_clear) = (Arc::clone(&tree), Arc::clone(&n2));
        let t0_key = intern_tenant("t0");
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                2,
                Some(Box::new(move |_| {
                    n2_clear.tenant_last_access_time.clear();
                    let n2_fill = Arc::clone(&n2_clear);
                    HIT_GAPS.with(|cell| {
                        *cell.borrow_mut() = (
                            0,
                            Some(Box::new(move |_| {
                                n2_fill.tenant_last_access_time.insert(t0_key, 1);
                                HIT_GAPS.with(|cell| {
                                    *cell.borrow_mut() = (
                                        1,
                                        Some(Box::new(move |_| {
                                            inside.insert_tokens(&pages("abxy"), "t1");
                                            inside.remove_tenant_all(&tenant("t0"));
                                        })),
                                    );
                                });
                            })),
                        );
                    });
                })),
            );
        });
        let hit = if fused {
            tree.match_and_insert_with(&pages("abcdef"), |_| None)
        } else {
            tree.match_prefix_with_counts(&pages("abcdef"))
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_token_count, 4 * PAGE_SIZE);
        assert_eq!(hit.tenant, tenant("t1"));
        let split_prefix = below(&tree.root);
        assert!(!Arc::ptr_eq(&split_prefix, &n1));
        assert_eq!(
            split_prefix.hit_count.load(Ordering::Relaxed),
            hits_before + 2,
            "split during retry (+1 from hit, +1 from abxy insert), fused={fused}"
        );
        assert_eq!(
            n1.hit_count.load(Ordering::Relaxed),
            hits_before + 1,
            "split suffix not double-credited, fused={fused}"
        );
    }

    let chain: String = ('a'..='t').collect();
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        for len in 1..=20 {
            tree.insert_tokens(&pages(&chain[..len]), "t0");
            if len <= 18 {
                tree.insert_tokens(&pages(&chain[..len]), "t1");
            }
        }
        let mut nodes = Vec::new();
        let mut curr = Arc::clone(&tree.root);
        for _ in 0..18 {
            curr = below(&curr);
            nodes.push(Arc::clone(&curr));
        }
        let before: Vec<u64> = nodes
            .iter()
            .map(|n| n.hit_count.load(Ordering::Relaxed))
            .collect();
        let inside = Arc::clone(&tree);
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                20,
                Some(Box::new(move |_| inside.remove_tenant_all(&tenant("t0")))),
            );
        });
        let hit = if fused {
            tree.match_and_insert_with(&pages(&chain), |_| None)
        } else {
            tree.match_prefix_with_counts(&pages(&chain))
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_token_count, 18 * PAGE_SIZE);
        assert_eq!(hit.tenant, tenant("t1"));
        for (i, (node, prev)) in nodes.iter().zip(before).enumerate() {
            assert_eq!(
                node.hit_count.load(Ordering::Relaxed),
                prev + 1,
                "depth {i}, fused={fused}"
            );
        }
    }
}

#[test]
fn a_retry_under_lfu_credits_split_halves_by_credited_span() {
    let below = |node: &NodeRef| Arc::clone(node.children.iter().next().unwrap().value());
    let cd_key = page_key_of(&pages("cd"), PAGE_SIZE);

    // Newly reached node M ("abcd") created after walk 1 and split by "abxy" before retry:
    // both halves share M.creation_time and must each receive +1 on the retry.
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pages("a"), "t0");
        let inside = Arc::clone(&tree);
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                1,
                Some(Box::new(move |_| {
                    inside.remove_tenant_all(&tenant("t0"));
                    inside.insert_tokens(&pages("abcd"), "t1");
                    inside.insert_tokens(&pages("abxy"), "t1");
                })),
            );
        });
        let hit = if fused {
            tree.match_and_insert_with(&pages("abcd"), |_| None)
        } else {
            tree.match_prefix_with_counts(&pages("abcd"))
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_token_count, 4 * PAGE_SIZE);
        assert_eq!(hit.tenant, tenant("t1"));
        let prefix = below(&tree.root);
        let suffix = Arc::clone(prefix.children.get(&cd_key).unwrap().value());
        assert_eq!(prefix.creation_time, suffix.creation_time);
        assert_eq!(
            prefix.hit_count.load(Ordering::Relaxed),
            3,
            "new split prefix (+1 insert abcd, +1 split abxy, +1 hit), fused={fused}"
        );
        assert_eq!(
            suffix.hit_count.load(Ordering::Relaxed),
            2,
            "new split suffix (+1 insert abcd, +1 hit), fused={fused}"
        );
    }

    // Node already split before walk 1: walk 1 credits only the prefix while the suffix is unowned;
    // once re-attached before retry, the prefix stays at +1 and the suffix gains its +1.
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pages("abcd"), "t0");
        tree.insert_tokens(&pages("abxy"), "t0");
        let prefix = below(&tree.root);
        let suffix = Arc::clone(prefix.children.get(&cd_key).unwrap().value());
        assert_eq!(prefix.creation_time, suffix.creation_time);
        suffix.tenant_last_access_time.clear();
        let prefix_before = prefix.hit_count.load(Ordering::Relaxed);
        let suffix_before = suffix.hit_count.load(Ordering::Relaxed);
        let (p_ref, s_ref) = (Arc::clone(&prefix), Arc::clone(&suffix));
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                2,
                Some(Box::new(move |_| {
                    p_ref.tenant_last_access_time.clear();
                    HIT_GAPS.with(|cell| {
                        *cell.borrow_mut() = (
                            0,
                            Some(Box::new(move |_| {
                                p_ref.tenant_last_access_time.insert(intern_tenant("t1"), 1);
                                s_ref.tenant_last_access_time.insert(intern_tenant("t1"), 1);
                            })),
                        );
                    });
                })),
            );
        });
        let hit = if fused {
            tree.match_and_insert_with(&pages("abcd"), |_| None)
        } else {
            tree.match_prefix_with_counts(&pages("abcd"))
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_token_count, 4 * PAGE_SIZE);
        assert_eq!(hit.tenant, tenant("t1"));
        assert_eq!(
            prefix.hit_count.load(Ordering::Relaxed),
            prefix_before + 1,
            "already-credited prefix stays +1, fused={fused}"
        );
        assert_eq!(
            suffix.hit_count.load(Ordering::Relaxed),
            suffix_before + 1,
            "uncredited pre-split suffix gains +1, fused={fused}"
        );
    }

    // Depth-1 partial match on M ("abcd") for query "abc" that splits before retry: both halves
    // lie within M's credited span [0, 4*PAGE_SIZE) and neither gets a second count.
    for fused in [false, true] {
        let tree = Arc::new(TokenTree::with_policy(EvictionPolicy::Lfu));
        tree.insert_tokens(&pages("abcd"), "t0");
        let orig = below(&tree.root);
        let hits_before = orig.hit_count.load(Ordering::Relaxed);
        let (inside, suffix_ref) = (Arc::clone(&tree), Arc::clone(&orig));
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                1,
                Some(Box::new(move |_| {
                    inside.insert_tokens(&pages("abxy"), "t1");
                    suffix_ref.tenant_last_access_time.clear();
                    HIT_GAPS.with(|cell| {
                        *cell.borrow_mut() = (
                            0,
                            Some(Box::new(move |_| {
                                suffix_ref
                                    .tenant_last_access_time
                                    .insert(intern_tenant("t1"), 1);
                            })),
                        );
                    });
                })),
            );
        });
        let hit = if fused {
            tree.match_and_insert_with(&pages("abc"), |_| None)
        } else {
            tree.match_prefix_with_counts(&pages("abc"))
        };
        assert!(HIT_GAPS.with(|cell| cell.take().1).is_none());
        assert_eq!(hit.matched_token_count, 3 * PAGE_SIZE);
        assert_eq!(hit.tenant, tenant("t1"));
        let prefix = below(&tree.root);
        let suffix = Arc::clone(prefix.children.get(&cd_key).unwrap().value());
        assert!(Arc::ptr_eq(&suffix, &orig));
        assert_eq!(prefix.creation_time, suffix.creation_time);
        assert_eq!(
            prefix.hit_count.load(Ordering::Relaxed),
            hits_before + 2,
            "partial split prefix (+1 hit, +1 abxy, no second hit), fused={fused}"
        );
        assert_eq!(
            suffix.hit_count.load(Ordering::Relaxed),
            hits_before + 1,
            "partial split suffix (+1 hit, no second hit), fused={fused}"
        );
    }
}

#[test]
fn a_capture_walk_stamps_a_switched_tenant_only_on_a_full_edge_and_respects_lfu() {
    let below = |node: &NodeRef| Arc::clone(node.children.iter().next().unwrap().value());

    struct FullCap {
        tree: Arc<TokenTree>,
        n1: NodeRef,
        n2: NodeRef,
        t0: TenantKey,
        drop_id: TenantId,
        saw_n2_touch: Rc<Cell<bool>>,
        saw_n1_capture: Rc<Cell<bool>>,
        retries: Rc<Cell<usize>>,
    }
    fn arm_full_cap(ctx: FullCap) {
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                0,
                Some(Box::new(move |node: &Node| {
                    if std::ptr::eq(node, Arc::as_ptr(&ctx.n1)) {
                        if ctx.retries.get() == 1 + MAX_HIT_RETRIES
                            && ctx.saw_n1_capture.replace(true)
                        {
                            ctx.tree.remove_tenant_all(&ctx.drop_id);
                            ctx.n2.tenant_last_access_time.clear();
                        } else {
                            ctx.n2.tenant_last_access_time.insert(ctx.t0.clone(), 1);
                        }
                    } else if ctx.saw_n2_touch.replace(true) {
                        ctx.saw_n2_touch.set(false);
                        ctx.retries.set(ctx.retries.get() + 1);
                        ctx.n2.tenant_last_access_time.clear();
                    }
                    arm_full_cap(ctx);
                })),
            );
        });
    }

    for policy in [EvictionPolicy::Lru, EvictionPolicy::Lfu] {
        for fused in [false, true] {
            let tree = Arc::new(TokenTree::with_policy(policy));
            for (path, id) in [("ab", "t0"), ("ab", "t1"), ("abcd", "t0")] {
                tree.insert_tokens(&pages(path), id);
            }
            let n1 = below(&tree.root);
            let n2 = below(&n1);
            let first = tree.match_prefix_with_counts(&pages("ab")).tenant;
            let other = if first.as_ref() == "t0" { "t1" } else { "t0" };
            let stamp_before = n1.tenant_last_access_time.get(other).unwrap();
            let hits_before = n1.hit_count.load(Ordering::Relaxed);
            let _ = next_timestamp();
            let retries = Rc::new(Cell::new(0));
            arm_full_cap(FullCap {
                tree: Arc::clone(&tree),
                n1: Arc::clone(&n1),
                n2,
                t0: intern_tenant("t0"),
                drop_id: Arc::clone(&first),
                saw_n2_touch: Rc::new(Cell::new(false)),
                saw_n1_capture: Rc::new(Cell::new(false)),
                retries: Rc::clone(&retries),
            });
            let hit = if fused {
                tree.match_and_insert_with(&pages("abcd"), |_| None)
            } else {
                tree.match_prefix_with_counts(&pages("abcd"))
            };
            HIT_GAPS.with(|cell| *cell.borrow_mut() = (0, None));
            assert_eq!(retries.get(), 1 + MAX_HIT_RETRIES);
            assert_eq!(hit.matched_token_count, 2 * PAGE_SIZE);
            assert_eq!(hit.tenant.as_ref(), other);
            assert!(
                n1.tenant_last_access_time.get(other).unwrap() > stamp_before,
                "{policy:?}, fused={fused}"
            );
            let expected_hits = hits_before + usize::from(policy == EvictionPolicy::Lfu) as u64;
            assert_eq!(
                n1.hit_count.load(Ordering::Relaxed),
                expected_hits,
                "{policy:?}, fused={fused}"
            );
        }
    }

    struct PartCap {
        n1: NodeRef,
        n2: NodeRef,
        t0: TenantKey,
        t1: TenantKey,
        stamp: u64,
        drop_id: TenantId,
        saw_n2_touch: Rc<Cell<bool>>,
        retries: Rc<Cell<usize>>,
    }
    fn arm_part_cap(ctx: PartCap) {
        HIT_GAPS.with(|cell| {
            *cell.borrow_mut() = (
                0,
                Some(Box::new(move |node: &Node| {
                    if std::ptr::eq(node, Arc::as_ptr(&ctx.n1)) {
                        ctx.n2
                            .tenant_last_access_time
                            .insert(ctx.t0.clone(), ctx.stamp);
                        ctx.n2
                            .tenant_last_access_time
                            .insert(ctx.t1.clone(), ctx.stamp);
                    } else if ctx.saw_n2_touch.replace(true) {
                        ctx.saw_n2_touch.set(false);
                        let n = ctx.retries.get();
                        ctx.retries.set(n + 1);
                        if n < 1 + MAX_HIT_RETRIES {
                            ctx.n2.tenant_last_access_time.clear();
                        } else {
                            ctx.n2.tenant_last_access_time.remove(&ctx.drop_id);
                        }
                    }
                    arm_part_cap(ctx);
                })),
            );
        });
    }

    let tree = Arc::new(TokenTree::new());
    for id in ["t0", "t1"] {
        tree.insert_tokens(&pages("ab"), id);
        tree.insert_tokens(&pages("abcdef"), id);
    }
    let n1 = below(&tree.root);
    let n2 = below(&n1);
    let first = tree.match_prefix_with_counts(&pages("abcd")).tenant;
    let other = if first.as_ref() == "t0" { "t1" } else { "t0" };
    let stamp_before = n2.tenant_last_access_time.get(other).unwrap();
    let _ = next_timestamp();
    let retries = Rc::new(Cell::new(0));
    arm_part_cap(PartCap {
        n1,
        n2: Arc::clone(&n2),
        t0: intern_tenant("t0"),
        t1: intern_tenant("t1"),
        stamp: stamp_before,
        drop_id: Arc::clone(&first),
        saw_n2_touch: Rc::new(Cell::new(false)),
        retries: Rc::clone(&retries),
    });
    let hit = tree.match_prefix_with_counts(&pages("abcd"));
    HIT_GAPS.with(|cell| *cell.borrow_mut() = (0, None));
    assert_eq!(retries.get(), 2 + MAX_HIT_RETRIES);
    assert_eq!(hit.matched_token_count, 4 * PAGE_SIZE);
    assert_eq!(hit.tenant.as_ref(), other);
    assert_eq!(n2.tenant_last_access_time.get(other).unwrap(), stamp_before);
}
