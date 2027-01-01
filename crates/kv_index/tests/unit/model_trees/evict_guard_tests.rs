//! Re-entrancy, same-shard concurrency, and eviction parity tests for `ModelTrees`.

use std::{sync::mpsc, thread};

use super::*;

fn same_shard_names<V>(
    map: &DashMap<String, Arc<V>, FxBuildHasher>,
    existing: &str,
    count: usize,
) -> Vec<String> {
    let _pin = map.get(existing).expect("existing key");
    let mut found = Vec::with_capacity(count);
    let mut idx = 0usize;
    while found.len() < count {
        let candidate = format!("same-shard-{existing}-{idx}");
        idx += 1;
        if candidate != existing && map.try_entry(candidate.clone()).is_none() {
            found.push(candidate);
        }
    }
    found
}

#[test]
fn concurrent_same_shard_insert_does_not_block_during_evict_string_and_token_trees() {
    let trees = Arc::new(ModelTrees::new(2));
    trees.string_tree_or_new("base").insert_text("hello", "w1");
    trees.token_tree_or_new("base").insert_tokens(&[1, 2], "w1");
    let string_peers = same_shard_names(&trees.string_trees, "base", 20);
    let token_peers = same_shard_names(&trees.token_trees, "base", 20);

    for peer in string_peers {
        let (in_each_tx, in_each_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let (wt, name) = (Arc::clone(&trees), peer.clone());
        let writer = thread::spawn(move || {
            if in_each_rx.recv().is_err() {
                return;
            }
            let _ = wt.string_tree_or_new(&name);
            let _ = wt.string_tree("base").unwrap();
            let _ = done_tx.send(());
        });

        let mut inserted_during_each = false;
        trees.evict_string_trees(1024, |model_id, _| {
            if model_id == "base" {
                let _ = in_each_tx.send(());
                inserted_during_each = done_rx.recv_timeout(Duration::from_secs(5)).is_ok();
            }
        });
        drop(in_each_tx);
        writer.join().unwrap();
        assert!(
            inserted_during_each,
            "string_tree_or_new({peer}) blocked while evict_string_trees ran `each`"
        );
        assert!(trees.string_tree(&peer).is_some());
    }

    for peer in token_peers {
        let (in_each_tx, in_each_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let (wt, name) = (Arc::clone(&trees), peer.clone());
        let writer = thread::spawn(move || {
            if in_each_rx.recv().is_err() {
                return;
            }
            let _ = wt.token_tree_or_new(&name);
            let _ = wt.token_tree("base").unwrap();
            let _ = done_tx.send(());
        });

        let mut inserted_during_each = false;
        trees.evict_token_trees(1024, |model_id, _| {
            if model_id == "base" {
                let _ = in_each_tx.send(());
                inserted_during_each = done_rx.recv_timeout(Duration::from_secs(5)).is_ok();
            }
        });
        drop(in_each_tx);
        writer.join().unwrap();
        assert!(
            inserted_during_each,
            "token_tree_or_new({peer}) blocked while evict_token_trees ran `each`"
        );
        assert!(trees.token_tree(&peer).is_some());
    }
}

#[test]
fn reentrant_same_shard_insert_inside_each_completes_without_deadlock() {
    let trees = Arc::new(ModelTrees::new(2));
    trees.string_tree_or_new("root").insert_text("prompt", "w1");
    trees.token_tree_or_new("root").insert_tokens(&[1, 2], "w1");
    let string_peers = same_shard_names(&trees.string_trees, "root", 20);
    let token_peers = same_shard_names(&trees.token_trees, "root", 20);

    let (done_tx, done_rx) = mpsc::channel();
    let t = Arc::clone(&trees);
    let worker = thread::spawn(move || {
        for peer in &string_peers {
            let mut visited = Vec::new();
            t.evict_string_trees(1024, |model_id, _| {
                visited.push(model_id.to_string());
                if model_id == "root" {
                    t.string_tree_or_new(peer).insert_text("fresh", "w1");
                }
            });
            assert!(!visited.iter().any(|m| m == peer));
        }
        for peer in &token_peers {
            let mut visited = Vec::new();
            t.evict_token_trees(1024, |model_id, _| {
                visited.push(model_id.to_string());
                if model_id == "root" {
                    t.token_tree_or_new(peer).insert_tokens(&[9, 10], "w1");
                }
            });
            assert!(!visited.iter().any(|m| m == peer));
        }
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("re-entrant same-shard insert inside `each` deadlocked");
    worker.join().unwrap();
    assert_eq!(trees.string_tree_count(), 21);
    assert_eq!(trees.token_tree_count(), 21);
}

#[test]
fn evict_string_and_token_trees_match_empty_and_multi_model_parity() {
    let empty = ModelTrees::new(4);
    let mut called = 0usize;
    empty.evict_string_trees(0, |_, _| called += 1);
    empty.evict_token_trees(0, |_, _| called += 1);
    assert_eq!(called, 0);

    let trees = ModelTrees::new(2);
    for (model, extra) in [("m1", "alpha beta"), ("m2", "gamma delta"), ("m3", "omega")] {
        let st = trees.string_tree_or_new(model);
        st.insert_text("old prompt", "w1");
        st.insert_text(extra, "w2");
        let tt = trees.token_tree_or_new(model);
        tt.insert_tokens(&[1, 2, 3, 4], "w1");
        tt.insert_tokens(&[5, 6, 7, 8], "w2");
    }

    let str_cap = 11 + NODE_WEIGHT;
    let mut seen_str = Vec::new();
    trees.evict_string_trees(str_cap, |model, tree| {
        seen_str.push((model.to_string(), tree.total_char_size()));
    });
    seen_str.sort();
    assert_eq!(seen_str.len(), 3);
    assert_eq!(
        seen_str.iter().map(|(m, _)| m.as_str()).collect::<Vec<_>>(),
        vec!["m1", "m2", "m3"]
    );
    for (_, size) in &seen_str {
        assert!(*size <= str_cap, "size {size} exceeded cap {str_cap}");
    }

    let mut seen_tok = Vec::new();
    trees.evict_token_trees(4, |model, tree| {
        seen_tok.push((model.to_string(), tree.total_token_size()));
    });
    seen_tok.sort();
    assert_eq!(
        seen_tok,
        vec![
            ("m1".to_string(), 4),
            ("m2".to_string(), 4),
            ("m3".to_string(), 4),
        ]
    );
}
