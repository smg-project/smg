//! The cases of a host's trees of sent prefixes: a model's tree, a worker
//! that left, the size each tree is held to, and the one pass at a time.

use super::*;
use crate::document::spec::PolicySpec;

const A: &str = "http://a:8000";
const B: &str = "http://b:8000";

impl SentTrees {
    /// How many models have a tree, for a case that reads whether one was
    /// asked for.
    pub(crate) fn models(&self) -> usize {
        self.standing.lock().models.len()
    }
}

/// The `cache_aware` preset as generation 1, with what `edit` writes.
fn document(edit: impl FnOnce(&mut PolicySpec)) -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a preset of this build");
    document.generation = 1;
    edit(&mut document);
    AppliedSpec::validate(&document).expect("the document validates")
}

/// The document whose `index` entry of the model `m` states `max_size` and
/// `sweep_s`: every other model reads the default entry.
fn sized(max_size: u64, sweep_s: u32) -> AppliedSpec {
    document(|document| {
        let entry = document.index.entry("m".into()).or_default();
        (entry.max_size, entry.sweep_s) = (max_size, sweep_s);
    })
}

/// Two prompts of four ids, one a worker.
fn filled(tree: &TokenTree) {
    tree.insert_tokens(&[1, 2, 3, 4], A);
    tree.insert_tokens(&[5, 6, 7, 8], B);
    assert_eq!(tree.total_token_size(), 8);
}

fn held(tree: &TokenTree, worker: &str) -> usize {
    tree.tenant_token_size(&worker.into())
}

/// A model's tree is made at its first ask, with a page of two ids, and
/// every later ask is handed that tree. Another model has another.
#[test]
fn a_models_tree_is_made_once_with_a_page_of_two_ids() {
    let trees = SentTrees::default();
    assert_eq!(trees.models(), 0);
    let first = trees.token_tree("m");
    assert_eq!(first.page_size(), SentTrees::PAGE);
    assert!(Arc::ptr_eq(&first, &trees.token_tree("m")));
    assert!(!Arc::ptr_eq(&first, &trees.token_tree("n")));
    assert_eq!(trees.models(), 2);
}

/// A worker that left is queued where it is told, and the next pass takes
/// it out of every model's tree. The worker that stays keeps its entries,
/// and a worker told with no tree standing is forgotten.
#[test]
fn a_pass_takes_a_worker_that_left_out_of_every_tree() {
    let trees = SentTrees::default();
    let spec = sized(1 << 20, 3_600);
    let now = Instant::now();
    trees.left(A);
    assert!(trees.due(&spec, now).is_none(), "no tree stands");
    let (m, n) = (trees.token_tree("m"), trees.token_tree("n"));
    filled(&m);
    filled(&n);
    assert!(trees.due(&spec, now).is_none(), "nobody left since");
    trees.left(A);
    assert_eq!(
        (held(&m, A), held(&n, A)),
        (4, 4),
        "the telling walks no tree"
    );
    trees.due(&spec, now).expect("a worker left").run();
    assert_eq!((held(&m, A), held(&n, A)), (0, 0));
    assert_eq!((held(&m, B), held(&n, B)), (4, 4));
    assert!(trees.due(&spec, now).is_none(), "told once");
}

/// Each model's tree is held to its own `index` entry, at that entry's
/// cadence: a pass brings the tree of the model whose cadence is past down
/// to its size, and leaves a tree under another entry as it stands. A
/// document that changes the entry changes what the same tree is held to
/// from its next pass on.
#[test]
fn a_tree_is_held_to_its_own_models_index_entry() {
    let trees = SentTrees::default();
    let before = Instant::now();
    let (m, n) = (trees.token_tree("m"), trees.token_tree("n"));
    let made = Instant::now();
    filled(&m);
    filled(&n);
    let second = Duration::from_secs(1);
    // The model `m` is held to 32 tokens every second: two pages at the
    // document's sixteen tokens a block, four ids. The model `n` reads the
    // default entry: 120 seconds.
    let spec = sized(32, 1);
    assert!(trees.due(&spec, before).is_none(), "inside the cadence");
    trees
        .due(&spec, made + second)
        .expect("a cadence past")
        .run();
    assert_eq!((m.total_token_size(), n.total_token_size()), (4, 8));
    assert!(trees.due(&spec, made + second).is_none(), "met this second");
    // A later document halves the entry: the tree that stands is held to
    // it at its next pass, and it is the same tree.
    let halved = sized(16, 1);
    trees
        .due(&halved, made + 2 * second)
        .expect("the next")
        .run();
    // A prompt leaves whole: the four ids that stood are one prompt's.
    assert_eq!((m.total_token_size(), n.total_token_size()), (0, 8));
    assert!(Arc::ptr_eq(&m, &trees.token_tree("m")));
    // The other model's cadence comes at 120 seconds.
    trees
        .due(&sized(32, 1), made + 120 * second)
        .expect("both")
        .run();
    assert_eq!(n.total_token_size(), 8, "under its entry's size");
}

/// The size counts tokens, and a page of the tree is one block of the
/// document's size, whatever size a request stated: a tree is held to
/// `max_size` divided by that size, in pages, and to one page at least.
/// The engine's own record of sent prefixes is held by the same rule
/// under a tree index, over the size its workers registered. So one
/// `max_size` holds twice the pages under blocks half as long.
#[test]
fn a_trees_size_is_its_bound_in_tokens_over_the_documents_block_size() {
    let spec = |max_size: u64, block: u32| {
        document(|document| {
            document.view.block_size = Some(block);
            let entry = document.index.entry("m".into()).or_default();
            (entry.max_size, entry.sweep_s) = (max_size, 1);
        })
    };
    // What a pass under `max_size` and blocks of `block` tokens leaves of
    // five pages: two prompts of two pages, then one of one page.
    let left = |max_size: u64, block: u32| {
        let trees = SentTrees::default();
        let m = trees.token_tree("m");
        let made = Instant::now();
        filled(&m);
        m.insert_tokens(&[9, 10], A);
        let pass = trees.due(&spec(max_size, block), made + Duration::from_secs(1));
        pass.expect("a cadence past").run();
        m.total_token_size()
    };
    assert_eq!(left(80, 16), 10, "five blocks of sixteen");
    assert_eq!(left(79, 16), 6, "four pages: the oldest prompt leaves");
    assert_eq!(left(40, 8), 10, "five blocks of eight");
    assert_eq!(left(32, 16), 2, "two pages: the two oldest leave");
    assert_eq!(left(1, 16), 2, "one page at least");
    assert_eq!(left(u64::MAX, 1), 10);
}

/// An entry whose cadence is the longest starts no pass, at a tick later
/// than that cadence too: its tree is held to no size, whatever the
/// entry's size reads.
#[test]
fn a_cadence_at_its_longest_starts_no_pass() {
    let trees = SentTrees::default();
    let m = trees.token_tree("m");
    filled(&m);
    let spec = sized(1, u32::MAX);
    let late = Instant::now() + Duration::from_secs(u64::from(u32::MAX) + 1);
    assert!(trees.due(&spec, late).is_none());
    assert_eq!(m.total_token_size(), 8);
}

/// One pass runs at a time: a tick that finds a pass's work unfinished
/// starts none, and a worker that left meanwhile waits for the tick behind
/// that work's end.
#[test]
fn a_tick_that_finds_a_pass_running_starts_none_and_keeps_who_left() {
    let trees = SentTrees::default();
    let spec = sized(1 << 20, 3_600);
    let now = Instant::now();
    let m = trees.token_tree("m");
    filled(&m);
    trees.left(A);
    let running = trees.due(&spec, now).expect("a worker left");
    trees.left(B);
    assert!(trees.due(&spec, now).is_none(), "the first still runs");
    running.run();
    assert_eq!((held(&m, A), held(&m, B)), (0, 4));
    trees.due(&spec, now).expect("the second's turn").run();
    assert_eq!(held(&m, B), 0);
    // A pass that never ran lets the next tick start one all the same.
    trees.left(A);
    drop(trees.due(&spec, now).expect("a pass"));
    trees.left(A);
    assert!(trees.due(&spec, now).is_some());
}
