//! A path of a tree is as deep as the prompts inserted along it nest: each
//! shorter prefix of the one before splits it once more. Purging a tenant,
//! evicting from the token tree and dropping a tree must hold on such a path
//! with a small thread stack. Each
//! case runs again in a child process, since a stack overflow aborts the
//! process instead of failing the case.
#![expect(clippy::expect_used)]

use std::{process::Command, sync::Arc};

use kv_index::{TenantId, TokenTree, Tree};

mod common;

/// The variable that tells a child which case to run.
const CHILD: &str = "KV_INDEX_DEEP_PATHS_CHILD";
const DEPTH: usize = 3_000;
const STACK: usize = 256 * 1024;

fn text_path() -> Tree {
    let tree = Tree::new();
    let text = "a".repeat(DEPTH);
    for len in (1..=DEPTH).rev() {
        tree.insert_text(&text[..len], "w0");
    }
    tree
}

fn token_path() -> TokenTree {
    let tree = TokenTree::new();
    let page = tree.page_size();
    let tokens = vec![7; DEPTH * page];
    for pages in (1..=DEPTH).rev() {
        tree.insert_tokens(&tokens[..pages * page], "w0");
    }
    tree
}

fn on_small_stack(work: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(STACK)
        .spawn(work)
        .expect("the thread starts")
        .join()
        .expect("the work returns");
}

fn in_child(case: &str, work: impl FnOnce()) {
    if std::env::var_os(CHILD).is_some() {
        work();
        return;
    }
    let output = Command::new(std::env::current_exe().expect("the path of this binary"))
        .args([case, "--exact", "--test-threads=1"])
        .env(CHILD, case)
        .output()
        .expect("the child runs");
    assert!(
        output.status.success(),
        "{case} failed in its child: {:?}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "{case} did not run in its child"
    );
}

#[test]
fn purge_holds_on_a_deep_text_path() {
    in_child("purge_holds_on_a_deep_text_path", || {
        let tree = Arc::new(text_path());
        let tenant: TenantId = Arc::from("w0");
        assert_eq!(tree.tenant_char_size(&tenant), DEPTH * (1 + 1024));
        let purged = Arc::clone(&tree);
        let gone = tenant.clone();
        on_small_stack(move || purged.remove_tenant_all(&gone));
        assert_eq!(tree.tenant_char_size(&tenant), 0);
    });
}

#[test]
fn purge_holds_on_a_deep_token_path() {
    in_child("purge_holds_on_a_deep_token_path", || {
        let tree = Arc::new(token_path());
        let tenant: TenantId = Arc::from("w0");
        assert_eq!(tree.tenant_token_size(&tenant), DEPTH * tree.page_size());
        let purged = Arc::clone(&tree);
        let gone = tenant.clone();
        on_small_stack(move || purged.remove_tenant_all(&gone));
        assert_eq!(tree.tenant_token_size(&tenant), 0);
    });
}

#[test]
fn drop_holds_on_a_deep_text_path() {
    in_child("drop_holds_on_a_deep_text_path", || {
        let tree = text_path();
        on_small_stack(move || drop(tree));
    });
}

#[test]
fn drop_holds_on_a_deep_token_path() {
    in_child("drop_holds_on_a_deep_token_path", || {
        let tree = token_path();
        on_small_stack(move || drop(tree));
    });
}

#[test]
fn eviction_by_size_holds_on_a_deep_token_path() {
    in_child("eviction_by_size_holds_on_a_deep_token_path", || {
        let tree = Arc::new(token_path());
        assert_eq!(tree.total_token_size(), DEPTH * tree.page_size());
        let evicted = Arc::clone(&tree);
        on_small_stack(move || evicted.evict_tenant_by_size(0));
        assert_eq!(tree.total_token_size(), 0);
    });
}

#[test]
fn eviction_by_tenant_holds_on_a_deep_token_path() {
    in_child("eviction_by_tenant_holds_on_a_deep_token_path", || {
        let tree = Arc::new(token_path());
        let tenant: TenantId = Arc::from("w0");
        assert_eq!(tree.tenant_token_size(&tenant), DEPTH * tree.page_size());
        let evicted = Arc::clone(&tree);
        let gone = tenant.clone();
        on_small_stack(move || evicted.evict_tenant(&gone, 0));
        assert_eq!(tree.tenant_token_size(&tenant), 0);
    });
}

/// Lookup and capped-selection invariants of [`kv_index::ChainIndex`]: partial-holder scoring,
/// draw clamping, reservoir tracking across partial ties and floor rises, and whole-word group
/// settlement.
mod chain_walk_invariants {
    use std::collections::BTreeMap;

    use kv_index::{ChainBlockMap, ChainIndex, ContentHash, SequenceHash, StoredBlock};

    use super::common::{blocks_of, content};

    const EVERY: [u64; 16] = [u64::MAX; 16];

    fn chain_contents(stream: u64, len: usize) -> Vec<ContentHash> {
        (0..len).map(|pos| content(stream, pos)).collect()
    }

    fn seq_hashes(blocks: &[StoredBlock]) -> Vec<SequenceHash> {
        blocks.iter().map(|block| block.seq_hash).collect()
    }

    fn scores_of(index: &ChainIndex, contents: &[ContentHash]) -> BTreeMap<u32, u32> {
        index
            .find_matches(contents, false)
            .scores
            .into_iter()
            .collect()
    }

    fn sorted_kept(kept: &[(u32, u32)]) -> Vec<(u32, u32)> {
        let mut out = kept.to_vec();
        out.sort_unstable();
        out
    }

    fn fleet_index(workers: usize) -> (ChainIndex, Vec<ChainBlockMap>) {
        let index = ChainIndex::with_max_workers(workers);
        for worker in 0..workers {
            assert_eq!(
                index.intern_worker(&format!("w{worker}")),
                Ok(worker as u32)
            );
        }
        let maps = (0..workers).map(|_| ChainBlockMap::default()).collect();
        (index, maps)
    }

    fn store_prefix(
        index: &ChainIndex,
        maps: &mut [ChainBlockMap],
        worker: usize,
        blocks: &[StoredBlock],
    ) {
        let result = index.apply_stored(worker as u32, blocks, None, &mut maps[worker]);
        assert!(result.is_ok(), "prefix store failed: {result:?}");
    }

    #[test]
    fn partial_holder_is_scored_when_alive_and_full_holders_partition_word() {
        let (index, mut maps) = fleet_index(64);
        let contents = chain_contents(1, 4);
        let blocks = blocks_of(&contents);

        store_prefix(&index, &mut maps, 0, &blocks[..2]);
        for worker in 1..64 {
            store_prefix(&index, &mut maps, worker, &blocks);
        }
        index
            .apply_stored(0, &blocks[2..3], Some(blocks[1].seq_hash), &mut maps[0])
            .expect("partial child store");

        let head = seq_hashes(&blocks[..2]);
        for (worker, map) in maps.iter_mut().enumerate().skip(1) {
            index.apply_removed(worker as u32, &head, map);
        }

        let stats = index.stats();
        assert_eq!(stats.runs_live, 2);
        assert_eq!(stats.partial_entries, 1);
        assert_eq!(scores_of(&index, &contents), BTreeMap::from([(0, 3)]));

        let mut kept = Vec::new();
        index.deepest_into(&contents, |c| c.0, &EVERY, 4, |_| 0, &mut kept);
        assert_eq!(kept, vec![(0, 3)]);
    }

    #[test]
    fn deepest_into_clamps_out_of_range_draw_answers_to_last() {
        let (index, mut maps) = fleet_index(66);
        let full_contents = chain_contents(10, 4);
        let full_blocks = blocks_of(&full_contents);
        for worker in 0..4 {
            store_prefix(&index, &mut maps, worker, &full_blocks);
        }

        let mut kept = Vec::new();
        for answer in [None, Some(u32::MAX)] {
            let mut asked = Vec::new();
            index.deepest_into(
                &full_contents,
                |c| c.0,
                &EVERY,
                2,
                |under| {
                    asked.push(under);
                    answer.unwrap_or(under)
                },
                &mut kept,
            );
            assert_eq!(asked, vec![4, 3]);
            assert_eq!(kept, vec![(3, 4), (2, 4)]);
        }

        let multi_contents = chain_contents(11, 4);
        let multi_blocks = blocks_of(&multi_contents);
        for worker in [0, 1, 64, 65] {
            store_prefix(&index, &mut maps, worker, &multi_blocks);
        }
        for answer in [None, Some(u32::MAX)] {
            let mut asked = Vec::new();
            index.deepest_into(
                &multi_contents,
                |c| c.0,
                &EVERY,
                2,
                |under| {
                    asked.push(under);
                    answer.unwrap_or(under)
                },
                &mut kept,
            );
            assert_eq!(asked, vec![4, 3]);
            assert_eq!(kept, vec![(65, 4), (64, 4)]);
        }

        let partial_contents = chain_contents(12, 10);
        let partial_blocks = blocks_of(&partial_contents);
        store_prefix(&index, &mut maps, 0, &partial_blocks);
        store_prefix(&index, &mut maps, 1, &partial_blocks[..2]);
        store_prefix(&index, &mut maps, 2, &partial_blocks[..2]);
        store_prefix(&index, &mut maps, 3, &partial_blocks[..5]);

        for answer in [None, Some(u32::MAX)] {
            let mut asked = Vec::new();
            index.deepest_into(
                &partial_contents,
                |c| c.0,
                &[!1u64],
                2,
                |under| {
                    asked.push(under);
                    answer.unwrap_or(under)
                },
                &mut kept,
            );
            assert_eq!(asked, vec![2]);
            assert_eq!(sorted_kept(&kept), vec![(1, 2), (3, 5)]);
        }
    }

    #[test]
    fn deepest_into_partial_single_slot_ties_grow_the_draw_domain() {
        let (index, mut maps) = fleet_index(8);
        let contents = chain_contents(20, 10);
        let blocks = blocks_of(&contents);

        store_prefix(&index, &mut maps, 0, &blocks);
        store_prefix(&index, &mut maps, 1, &blocks[..5]);
        store_prefix(&index, &mut maps, 2, &blocks[..2]);
        store_prefix(&index, &mut maps, 3, &blocks[..2]);
        store_prefix(&index, &mut maps, 4, &blocks[..2]);
        assert_eq!(index.stats().runs_live, 1);
        assert_eq!(index.stats().partial_entries, 4);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &[!1u64],
            2,
            |under| {
                asked.push(under);
                if under == 2 {
                    0
                } else {
                    1
                }
            },
            &mut kept,
        );
        assert_eq!(asked, vec![2, 3]);
        assert_eq!(sorted_kept(&kept), vec![(1, 5), (3, 2)]);
    }

    #[test]
    fn deepest_into_partial_eviction_keeps_the_draw_domain_while_floor_stays() {
        let (index, mut maps) = fleet_index(8);
        let contents = chain_contents(21, 10);
        let blocks = blocks_of(&contents);

        store_prefix(&index, &mut maps, 0, &blocks);
        for worker in 1..=4 {
            store_prefix(&index, &mut maps, worker, &blocks[..2]);
        }
        store_prefix(&index, &mut maps, 5, &blocks[..5]);
        store_prefix(&index, &mut maps, 6, &blocks[..2]);
        assert_eq!(index.stats().runs_live, 1);
        assert_eq!(index.stats().partial_entries, 6);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &[!1u64],
            3,
            |under| {
                asked.push(under);
                if under == 5 {
                    2
                } else {
                    0
                }
            },
            &mut kept,
        );
        assert_eq!(asked, vec![4, 3, 5]);
        assert_eq!(sorted_kept(&kept), vec![(2, 2), (3, 2), (5, 5)]);
    }

    #[test]
    fn deepest_into_partial_eviction_resets_the_draw_domain_when_floor_rises() {
        let (index, mut maps) = fleet_index(8);
        let contents = chain_contents(22, 10);
        let blocks = blocks_of(&contents);

        store_prefix(&index, &mut maps, 0, &blocks);
        store_prefix(&index, &mut maps, 1, &blocks[..2]);
        for worker in 2..=5 {
            store_prefix(&index, &mut maps, worker, &blocks[..5]);
        }
        assert_eq!(index.stats().runs_live, 1);
        assert_eq!(index.stats().partial_entries, 5);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &[!1u64],
            3,
            |under| {
                asked.push(under);
                under - 1
            },
            &mut kept,
        );
        assert_eq!(asked, vec![4]);
        assert_eq!(sorted_kept(&kept), vec![(2, 5), (3, 5), (4, 5)]);
    }

    #[test]
    fn deepest_into_settle_replaces_shallower_kept_entries_without_spurious_draws() {
        let (index, mut maps) = fleet_index(16);
        let contents = chain_contents(40, 8);
        let blocks = blocks_of(&contents);

        for worker in 2..6 {
            store_prefix(&index, &mut maps, worker, &blocks);
        }
        for worker in 0..2 {
            store_prefix(&index, &mut maps, worker, &blocks[..4]);
        }
        assert_eq!(index.stats().runs_live, 1);
        assert_eq!(index.stats().partial_entries, 2);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &EVERY,
            4,
            |under| {
                asked.push(under);
                0
            },
            &mut kept,
        );
        assert!(asked.is_empty());
        assert_eq!(sorted_kept(&kept), vec![(2, 8), (3, 8), (4, 8), (5, 8)]);

        for worker in 6..14 {
            store_prefix(&index, &mut maps, worker, &blocks);
        }
        asked.clear();
        index.deepest_into(
            &contents,
            |c| c.0,
            &EVERY,
            4,
            |under| {
                asked.push(under);
                0
            },
            &mut kept,
        );
        assert_eq!(asked, vec![12, 11, 10, 9]);
        assert_eq!(kept, vec![(2, 8), (3, 8), (4, 8), (5, 8)]);
    }

    #[test]
    fn deepest_into_settle_counts_deeper_partial_entries_against_the_cap() {
        let (index, mut maps) = fleet_index(8);
        let contents = chain_contents(50, 24);
        let blocks = blocks_of(&contents);

        for worker in 0..3 {
            store_prefix(&index, &mut maps, worker, &blocks[..8]);
        }
        store_prefix(&index, &mut maps, 5, &blocks);
        for worker in 3..5 {
            store_prefix(&index, &mut maps, worker, &blocks[..12]);
        }
        let stats = index.stats();
        assert_eq!(stats.runs_live, 2);
        assert_eq!(stats.partial_entries, 2);

        let mut asked = Vec::new();
        let mut kept = Vec::new();
        index.deepest_into(
            &contents,
            |c| c.0,
            &EVERY,
            4,
            |under| {
                asked.push(under);
                0
            },
            &mut kept,
        );
        assert_eq!(asked, vec![3]);
        assert_eq!(sorted_kept(&kept), vec![(0, 8), (3, 12), (4, 12), (5, 24)]);
    }
}
