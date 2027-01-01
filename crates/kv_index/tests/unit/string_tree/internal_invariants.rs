use super::*;

struct SetDoneOnDrop<'a>(&'a AtomicBool);

impl Drop for SetDoneOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

struct ResetRetryOverrideOnDrop;

impl Drop for ResetRetryOverrideOnDrop {
    fn drop(&mut self) {
        PATH_LOOKUP_RETRY_OVERRIDE.with(|cell| cell.set(None));
    }
}

fn probe_shard_count(map: &DashMap<char, NodeRef, CharHasherBuilder>) -> usize {
    let mut held = Vec::new();
    for code in 0u32..4096 {
        if let Some(ch) = char::from_u32(code) {
            if let Some(entry) = map.try_entry(ch) {
                held.push(entry);
            }
        }
    }
    held.len()
}

#[test]
fn non_root_children_maps_use_compact_shard_count_while_root_uses_root_shards() {
    let tree = Tree::new();
    tree.insert_text("apple", "t1");
    tree.insert_text("application", "t2");

    let split = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let leaf = Arc::clone(split.children.get(&'e').unwrap().value());

    assert_eq!(probe_shard_count(&tree.root.children), ROOT_SHARD_COUNT);
    assert_eq!(probe_shard_count(&split.children), NODE_SHARD_COUNT);
    assert_eq!(probe_shard_count(&leaf.children), NODE_SHARD_COUNT);
}

#[test]
fn node_parent_is_matches_only_the_direct_parent() {
    let tree = Tree::new();
    tree.insert_text("apple", "t1");
    tree.insert_text("application", "t2");

    let appl = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let leaf = Arc::clone(appl.children.get(&'e').unwrap().value());

    assert!(node_parent_is(&leaf, &appl));
    assert!(!node_parent_is(&leaf, &tree.root));
    assert!(node_parent_is(&appl, &tree.root));
    assert!(!node_parent_is(&tree.root, &tree.root));
}

#[test]
fn path_from_root_status_retries_past_self_similar_first_char_split() {
    let tree = Tree::new();
    tree.insert_text("a_a", "t1");
    let leaf = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let root_refs = Arc::strong_count(&tree.root);
    let done = AtomicBool::new(false);

    let status = thread::scope(|scope| {
        let _scope_done = SetDoneOnDrop(&done);
        let mut entry = tree.root.children.get_mut(&'a').unwrap();
        let worker = scope.spawn(|| {
            let _worker_done = SetDoneOnDrop(&done);
            path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch)
        });

        // Wait until the worker upgrades `leaf.parent` to `tree.root` before reparenting `leaf`.
        while Arc::strong_count(&tree.root) == root_refs && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }

        let split_node = Arc::new(Node {
            children: new_children_map(),
            text: RwLock::new(NodeText::new("a_".to_string())),
            tenant_last_access_time: new_tenant_map(),
            parent: RwLock::new(Some(Arc::downgrade(&tree.root))),
            parent_ptr: AtomicUsize::new(Arc::as_ptr(&tree.root) as usize),
            last_tenant: RwLock::new(None),
            leaf_state: AtomicU32::new(0),
            path_hash: AtomicU64::new(0),
            children_epoch: AtomicU64::new(0),
        });
        split_node.children.insert('a', Arc::clone(&leaf));
        {
            let mut text_guard = leaf.text.write();
            *leaf.parent.write() = Some(Arc::downgrade(&split_node));
            leaf.parent_ptr
                .store(Arc::as_ptr(&split_node) as usize, Ordering::Release);
            *text_guard = NodeText::new("a".to_string());
        }
        *entry.value_mut() = split_node;
        drop(entry);

        worker.join().unwrap()
    });

    assert_eq!(status, PathLookup::Found("a_a".to_string()));
}

#[test]
fn path_from_root_status_retries_when_merge_starts_mid_lookup() {
    let tree = Tree::new();
    tree.insert_text("alpha", "t1");
    let leaf = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    let done = AtomicBool::new(false);

    let status = thread::scope(|scope| {
        let _scope_done = SetDoneOnDrop(&done);
        let parent_guard = leaf.parent.write();
        let worker = scope.spawn(|| {
            let _worker_done = SetDoneOnDrop(&done);
            let _reset_override = ResetRetryOverrideOnDrop;
            PATH_LOOKUP_RETRY_OVERRIDE.with(|cell| cell.set(Some(1)));
            path_from_root_status(&tree.root, &leaf, &tree.active_merges, &tree.merge_epoch)
        });

        // `leaf.text.try_write().is_none()` proves the worker passed the pre-read idle check.
        while leaf.text.try_write().is_some() && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }

        tree.active_merges.fetch_add(1, Ordering::AcqRel);
        tree.merge_epoch.fetch_add(1, Ordering::Release);
        tree.root.children.remove(&'a');
        drop(parent_guard);

        worker.join().unwrap()
    });

    tree.active_merges.fetch_sub(1, Ordering::Release);
    assert_eq!(status, PathLookup::RetryExhausted);
}

#[test]
fn entries_iter_rejects_detached_branch_when_merge_completes_mid_step() {
    for _ in 0..8 {
        let tree = Tree::new();
        tree.insert_text("hello", "w0");
        tree.insert_text("help", "w1");
        tree.insert_text("helpx", "w2");

        let mut iter = tree.iter_entries();
        let mut saw_hello = false;
        for (path, _) in iter.by_ref() {
            if path == "hello" {
                saw_hello = true;
                break;
            }
        }
        assert!(saw_hello);

        let hel = Arc::clone(tree.root.children.get(&'h').unwrap().value());
        let p_leaf = Arc::clone(hel.children.get(&'p').unwrap().value());
        let x_leaf = Arc::clone(p_leaf.children.get(&'x').unwrap().value());
        let x_refs = Arc::strong_count(&x_leaf);
        let done = AtomicBool::new(false);

        let next_entry = thread::scope(|scope| {
            let _scope_done = SetDoneOnDrop(&done);
            let text_guard = p_leaf.text.write();
            let worker = scope.spawn(|| {
                let _worker_done = SetDoneOnDrop(&done);
                iter.next()
            });

            while Arc::strong_count(&x_leaf) == x_refs && !done.load(Ordering::Acquire) {
                thread::yield_now();
            }
            for _ in 0..64 {
                thread::yield_now();
            }

            tree.root.children.remove(&'h');
            tree.merge_tree(&Tree::new());
            drop(text_guard);

            worker.join().unwrap()
        });

        assert!(next_entry.is_none());
    }
}

#[test]
fn entries_iter_invalidates_pushed_frame_epoch_when_merge_completes_mid_step() {
    let tree = Tree::new();
    tree.insert_text("aa", "w0");
    tree.insert_text("aabb", "w1");
    tree.insert_text("aabbcc", "w2");

    let mut iter = tree.iter_entries();
    let mut saw_aa = false;
    for (path, _) in iter.by_ref() {
        if path == "aa" {
            saw_aa = true;
            break;
        }
    }
    assert!(saw_aa);

    let aa = Arc::clone(tree.root.children.get(&'a').unwrap().value());
    tree.merge_tree(&Tree::new());
    let done = AtomicBool::new(false);

    let (next_entry, epoch_after) = thread::scope(|scope| {
        let _scope_done = SetDoneOnDrop(&done);
        let parent_guard = aa.parent.write();
        let worker = scope.spawn(|| {
            let _worker_done = SetDoneOnDrop(&done);
            iter.next()
        });

        // `aa.text.try_write().is_none()` proves `cur_merge_epoch` was loaded before the second merge.
        while aa.text.try_write().is_some() && !done.load(Ordering::Acquire) {
            thread::yield_now();
        }

        tree.merge_tree(&Tree::new());
        let epoch_after = tree.merge_epoch.load(Ordering::Acquire);
        drop(parent_guard);

        (worker.join().unwrap(), epoch_after)
    });

    assert_eq!(next_entry.expect("live child entry").0, "aabb");
    assert_eq!(
        iter.stack
            .last()
            .expect("pushed child frame")
            .verified_merge_epoch,
        epoch_after.wrapping_sub(1),
    );

    tree.root.children.remove(&'a');
    assert!(iter.next().is_none());
}
