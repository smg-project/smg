use super::*;

fn chain(contents: &[u64]) -> Vec<StoredBlock> {
    let hashes: Vec<ContentHash> = contents.iter().map(|&c| ContentHash(c)).collect();
    let prefixes = request_prefix_hashes(&hashes);
    hashes
        .iter()
        .zip(prefixes)
        .map(|(&content_hash, prefix)| StoredBlock {
            seq_hash: prefix,
            content_hash,
        })
        .collect()
}

#[test]
fn scores_the_longest_exact_prefix_only() {
    let mut reference = ReferenceIndexer::new();
    let blocks = chain(&[1, 2, 3, 4]);
    reference.apply_stored(7, &blocks, None).expect("store");
    let query: Vec<ContentHash> = [1, 2, 3, 4].iter().map(|&c| ContentHash(c)).collect();
    assert_eq!(reference.find_matches(&query).get(&7), Some(&4));
    let diverged: Vec<ContentHash> = [1, 9, 3, 4].iter().map(|&c| ContentHash(c)).collect();
    assert_eq!(reference.find_matches(&diverged).get(&7), Some(&1));
    let other: Vec<ContentHash> = [5, 2, 3].iter().map(|&c| ContentHash(c)).collect();
    assert!(reference.find_matches(&other).is_empty());
}

#[test]
fn stores_after_the_parent_and_rejects_unknown_parents() {
    let mut reference = ReferenceIndexer::new();
    let head = chain(&[1, 2]);
    reference.apply_stored(1, &head, None).expect("head");
    let tail = chain(&[1, 2, 3, 4]);
    reference
        .apply_stored(1, &tail[2..], Some(head[1].seq_hash))
        .expect("tail after parent");
    let query: Vec<ContentHash> = [1, 2, 3, 4].iter().map(|&c| ContentHash(c)).collect();
    assert_eq!(reference.find_matches(&query).get(&1), Some(&4));
    assert!(matches!(
        reference.apply_stored(1, &tail[2..], Some(SequenceHash(0xdead))),
        Err(ApplyError::ParentBlockNotFound)
    ));
    assert!(matches!(
        reference.apply_stored(2, &tail[2..], Some(head[1].seq_hash)),
        Err(ApplyError::WorkerNotTracked)
    ));
}

#[test]
fn removals_truncate_the_match() {
    let mut reference = ReferenceIndexer::new();
    let blocks = chain(&[1, 2, 3, 4]);
    reference.apply_stored(3, &blocks, None).expect("store");
    reference.apply_removed(3, &[blocks[3].seq_hash, blocks[2].seq_hash]);
    let query: Vec<ContentHash> = [1, 2, 3, 4].iter().map(|&c| ContentHash(c)).collect();
    assert_eq!(reference.find_matches(&query).get(&3), Some(&2));
    assert_eq!(reference.blocks().len(), 2);
    reference.apply_cleared(3);
    assert!(reference.find_matches(&query).is_empty());
    assert!(reference.blocks().is_empty());
}

/// An engine that names one place by two hashes (a twin: the same content under the same
/// parent) holds the place until the last of them is removed, whichever goes first.
#[test]
fn a_place_named_by_two_hashes_stays_until_the_last_is_removed() {
    let query: Vec<ContentHash> = [1, 2].iter().map(|&c| ContentHash(c)).collect();
    for first_removed in [0, 1] {
        let mut reference = ReferenceIndexer::new();
        let blocks = chain(&[1, 2]);
        reference.apply_stored(4, &blocks, None).expect("store");
        let twin = StoredBlock {
            seq_hash: SequenceHash(blocks[1].seq_hash.0 ^ 0x7777),
            content_hash: blocks[1].content_hash,
        };
        reference
            .apply_stored(4, &[twin], Some(blocks[0].seq_hash))
            .expect("twin");
        assert_eq!(reference.blocks().len(), 2);
        let names = [blocks[1].seq_hash, twin.seq_hash];
        reference.apply_removed(4, &[names[first_removed]]);
        assert_eq!(reference.find_matches(&query).get(&4), Some(&2));
        assert_eq!(reference.blocks().len(), 2);
        reference.apply_removed(4, &[names[1 - first_removed]]);
        assert_eq!(reference.find_matches(&query).get(&4), Some(&1));
        assert_eq!(reference.blocks().len(), 1);
    }
}
