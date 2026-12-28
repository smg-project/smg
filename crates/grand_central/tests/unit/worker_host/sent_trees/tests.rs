use super::*;
use crate::document::spec::PolicySpec;

const A: &str = "http://a:8000";
const B: &str = "http://b:8000";

impl SentTrees {
    pub(crate) fn models(&self) -> usize {
        self.standing.lock().models.len()
    }
}

fn document(edit: impl FnOnce(&mut PolicySpec)) -> AppliedSpec {
    let mut document = PolicySpec::preset("cache_aware").expect("a preset of this build");
    document.generation = 1;
    edit(&mut document);
    AppliedSpec::validate(&document).expect("the document validates")
}

fn sized(max_size: u64, sweep_s: u32) -> AppliedSpec {
    document(|document| {
        let entry = document.index.entry("m".into()).or_default();
        (entry.max_size, entry.sweep_s) = (max_size, sweep_s);
    })
}

fn filled(tree: &TokenTree) {
    tree.insert_tokens(&[1, 2, 3, 4], A);
    tree.insert_tokens(&[5, 6, 7, 8], B);
    assert_eq!(tree.total_token_size(), 8);
}

fn held(tree: &TokenTree, worker: &str) -> usize {
    tree.tenant_token_size(&worker.into())
}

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

#[test]
fn a_tree_is_held_to_its_own_models_index_entry() {
    let trees = SentTrees::default();
    let before = Instant::now();
    let (m, n) = (trees.token_tree("m"), trees.token_tree("n"));
    let made = Instant::now();
    filled(&m);
    filled(&n);
    let second = Duration::from_secs(1);
    // At 16 tokens per block, 32 tokens allow four ids. Model `n` uses the 120-second default.
    let spec = sized(32, 1);
    assert!(trees.due(&spec, before).is_none(), "inside the cadence");
    trees
        .due(&spec, made + second)
        .expect("a cadence past")
        .run();
    assert_eq!((m.total_token_size(), n.total_token_size()), (4, 8));
    assert!(trees.due(&spec, made + second).is_none(), "met this second");
    let halved = sized(16, 1);
    trees
        .due(&halved, made + 2 * second)
        .expect("the next")
        .run();
    assert_eq!((m.total_token_size(), n.total_token_size()), (0, 8));
    assert!(Arc::ptr_eq(&m, &trees.token_tree("m")));
    trees
        .due(&sized(32, 1), made + 120 * second)
        .expect("both")
        .run();
    assert_eq!(n.total_token_size(), 8, "under its entry's size");
}

#[test]
fn a_trees_size_is_its_bound_in_tokens_over_the_documents_block_size() {
    let spec = |max_size: u64, block: u32| {
        document(|document| {
            document.view.block_size = Some(block);
            let entry = document.index.entry("m".into()).or_default();
            (entry.max_size, entry.sweep_s) = (max_size, 1);
        })
    };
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
    trees.left(A);
    drop(trees.due(&spec, now).expect("a pass"));
    trees.left(A);
    assert!(trees.due(&spec, now).is_some());
}

#[test]
fn forget_workers_and_forget_all_purge_synchronously_with_optional_model_scope() {
    let trees = SentTrees::default();
    let (m, n) = (trees.token_tree("m"), trees.token_tree("n"));
    filled(&m);
    filled(&n);

    trees.forget_workers(&[A], Some("m"));
    assert_eq!((held(&m, A), held(&m, B)), (0, 4));
    assert_eq!((held(&n, A), held(&n, B)), (4, 4));

    trees.forget_workers(&[A], None);
    assert_eq!((held(&n, A), held(&n, B)), (0, 4));

    trees.forget_all(Some("m"));
    assert_eq!(m.total_token_size(), 0);
    assert_eq!(held(&n, B), 4);

    trees.forget_all(None);
    assert_eq!(n.total_token_size(), 0);
}

#[test]
fn reset_swaps_generation_and_reclaims_old_trees_off_thread() {
    let trees = SentTrees::default();
    let spec = sized(1 << 20, u32::MAX);
    let before = trees.token_tree("m");
    filled(&before);
    assert_eq!(trees.generation(), 0);
    trees.reset();
    assert_eq!(trees.generation(), 1);

    let after = trees.token_tree("m");
    assert!(!Arc::ptr_eq(&before, &after));
    assert_eq!(after.total_token_size(), 0);
    assert_eq!(held(&before, A), 4);

    let weak = Arc::downgrade(&before);
    drop(before);
    assert_eq!(
        weak.strong_count(),
        1,
        "detached tree stays pinned in retired until the sweep pass runs"
    );
    let pass = trees
        .due(&spec, Instant::now())
        .expect("retired tree schedules a sweep pass");
    std::thread::spawn(move || pass.run())
        .join()
        .expect("sweep pass finishes");
    assert_eq!(weak.strong_count(), 0);
}

#[test]
fn reset_retires_trees_for_sweep_pass_and_reclaims_cached_contents_off_thread() {
    let trees = SentTrees::default();
    let spec = sized(1 << 20, u32::MAX);
    let now = Instant::now();

    let sole = trees.token_tree("sole");
    filled(&sole);
    let sole_weak = Arc::downgrade(&sole);
    drop(sole);

    let cached = trees.token_tree("cached");
    filled(&cached);

    trees.reset();
    assert_eq!(
        sole_weak.strong_count(),
        1,
        "reset must retain detached trees for the sweep worker instead of spawning or dropping inline"
    );
    assert_eq!(
        cached.total_token_size(),
        8,
        "reset must not synchronously walk detached trees on the caller thread"
    );

    let pass = trees
        .due(&spec, now)
        .expect("retired trees must schedule a sweep pass even when no model is live");
    std::thread::spawn(move || pass.run())
        .join()
        .expect("sweep pass finishes");

    assert_eq!(
        sole_weak.strong_count(),
        0,
        "sweep pass must free exclusively owned detached trees off-thread"
    );
    assert_eq!(
        cached.total_token_size(),
        0,
        "sweep pass must evict detached tree contents even while an idle table still holds an Arc"
    );
    assert!(
        trees.due(&spec, now).is_none(),
        "retired trees are drained once"
    );
}
