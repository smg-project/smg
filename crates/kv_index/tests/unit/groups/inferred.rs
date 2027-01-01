use super::*;

#[test]
fn leaf_only_checkpoint_caps_interior_prefixes_and_hits_leaf() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let main: Vec<(SequenceHash, ContentHash)> = contents(6)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &main);
    let path = prefixes(6);

    for depth in 1..6 {
        assert_eq!(
            view.cap(&path, depth, 16),
            Cap { depth: 0, by: None },
            "interior depth {depth} has no recurrent state"
        );
    }
    assert_eq!(view.cap(&path, 6, 16), Cap { depth: 6, by: None });
}

#[test]
fn branch_point_becomes_checkpoint_and_longer_prefix_caps_back_to_it() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let main: Vec<(SequenceHash, ContentHash)> = contents(6)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &main);

    let branch_contents = [ContentHash(500), ContentHash(501)];
    let branch_blocks = [
        (SequenceHash(2000), branch_contents[0]),
        (SequenceHash(2001), branch_contents[1]),
    ];
    view.main_stored(Some(engine(2)), &branch_blocks);

    let main_path = prefixes(6);
    assert_eq!(view.cap(&main_path, 2, 16).depth, 0);
    assert_eq!(view.cap(&main_path, 3, 16).depth, 3);
    assert_eq!(view.cap(&main_path, 5, 16).depth, 3);
    assert_eq!(view.cap(&main_path, 6, 16).depth, 6);

    let mut branch_all = contents(3);
    branch_all.extend_from_slice(&branch_contents);
    let branch_path = request_prefix_hashes(&branch_all);
    assert_eq!(view.cap(&branch_path, 4, 16).depth, 3);
    assert_eq!(view.cap(&branch_path, 5, 16).depth, 5);
}

#[test]
fn duplicate_stores_and_chunked_extensions_create_no_false_checkpoints() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let all: Vec<(SequenceHash, ContentHash)> = contents(6)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &all[..3]);
    view.main_stored(None, &all[..3]);
    let path = prefixes(6);
    assert_eq!(view.cap(&path, 1, 16).depth, 0);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);
    assert_eq!(view.cap(&path, 3, 16).depth, 3);

    view.main_stored(Some(engine(2)), &all[3..]);
    assert_eq!(view.cap(&path, 3, 16).depth, 0);
    assert_eq!(view.cap(&path, 6, 16).depth, 6);
}

#[test]
fn removal_reparent_clear_and_disable_preserve_inferred_invariants() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let all: Vec<(SequenceHash, ContentHash)> = contents(4)
        .into_iter()
        .enumerate()
        .map(|(at, content)| (engine(at), content))
        .collect();
    view.main_stored(None, &all);
    view.main_stored(Some(engine(1)), &[(SequenceHash(2000), ContentHash(500))]);
    let path = prefixes(4);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);

    view.main_removed(&[SequenceHash(2000)]);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);

    // Middle removal followed by re-store and orphan removal must not underflow or corrupt counts.
    view.main_removed(&[engine(1)]);
    view.main_stored(Some(engine(0)), &[all[1]]);
    view.main_removed(&[engine(2), engine(3)]);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);

    view.main_removed(&[engine(1), engine(0)]);
    {
        let inner = view.inner.read();
        let state = inner.inferred_state.as_ref().expect("inferred state");
        assert!(state.blocks.is_empty());
        assert!(state.checkpoints.is_empty());
    }

    // Clear resets blocks and checkpoints while keeping inferred state active.
    view.main_stored(None, &all);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);
    view.clear();
    view.main_stored(None, &all[..2]);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);

    // Restarted resets blocks and checkpoints while keeping inferred state active.
    view.restarted();
    view.main_stored(None, &all);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);

    // Disabling inferred state lifts the cap so explicit groups alone apply.
    view.set_inferred_state(false);
    assert_eq!(view.cap(&path, 2, 16).depth, 2);

    // Late enable over existing blocks marks the view incomplete until clear.
    view.set_inferred_state(true);
    assert!(!view.is_complete());
    assert_eq!(view.cap(&path, 2, 16).depth, 2);
    view.clear();
    assert!(view.is_complete());
    view.main_stored(None, &all);
    assert_eq!(view.cap(&path, 2, 16).depth, 0);
}

#[test]
fn twin_hashes_at_same_prefix_refcount_checkpoints() {
    let view = WorkerGroups::new();
    view.set_inferred_state(true);
    let content = ContentHash(100);
    view.main_stored(None, &[(SequenceHash(1), content)]);
    view.main_stored(None, &[(SequenceHash(2), content)]);
    let path = request_prefix_hashes(&[content]);
    assert_eq!(view.cap(&path, 1, 16).depth, 1);

    view.main_removed(&[SequenceHash(1)]);
    assert_eq!(view.cap(&path, 1, 16).depth, 1);

    view.main_removed(&[SequenceHash(2)]);
    assert_eq!(view.cap(&path, 1, 16).depth, 0);
}
