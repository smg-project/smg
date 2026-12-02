//! The cases of this gateway's side of the lent trees. Each goes through
//! the Grand Central crate's owner over this gateway's own answers, so
//! each fails where an answer does nothing. The owner's own cases stand
//! in the crate, over a case's host.

use std::{
    sync::{Arc, OnceLock},
    thread,
};

use kv_index::{
    hash_token_head, record_in, ContentHash, PlacementMap, SequenceHash, StoredBlock, TokenTree,
    Tree as StringTree,
};
use openai_protocol::UNKNOWN_MODEL_ID;
use smg_grand_central::{
    document::{IndexKind, IndexSpec, PolicySpec},
    engine::CacheIndexes,
};
use smg_worker::test_support::ready_worker;

use super::*;
use crate::{
    config::{types::PolicyConfig, RouterConfig},
    policies::kv_index::index_backend::{KvIndex, WorkerBlocks},
    routers::common::snapshot::WorkerRegistry,
};

const MODEL: &str = "llama";

/// The document the routing settings mean under `cache_aware` with a
/// tree held to `max_tree_size` tokens by a pass every `every_secs`
/// seconds.
fn document(max_tree_size: usize, every_secs: u64) -> PolicySpec {
    let config = RouterConfig {
        policy: PolicyConfig::cache_aware(0.5, 32, 1.1, every_secs, max_tree_size),
        ..RouterConfig::default()
    };
    config.policy_document().expect("the settings' document")
}

/// The owner under `document`, at pages of 16 tokens, over this gateway's
/// answers: made as the start makes it, in a cell of the case's own. A
/// case enters no runtime, so no task follows the case's registry.
fn owner(document: PolicySpec) -> Arc<LentTrees> {
    LentTrees::lend(&OnceLock::new(), &document, 16, &WorkerRegistry::new())
}

/// A cell of lent trees that holds `trees`, or nothing.
fn cell(trees: Option<Arc<LentTrees>>) -> Arc<OnceLock<Arc<LentTrees>>> {
    Arc::new(trees.map_or_else(OnceLock::new, OnceLock::from))
}

/// An `index` entry of `max_size` tokens trimmed every `sweep_s`
/// seconds.
fn entry(max_size: u64, sweep_s: u32) -> IndexSpec {
    let mut index = IndexSpec::default();
    index.max_size = max_size;
    index.sweep_s = sweep_s;
    index
}

/// Eight prompts of 64 tokens for one worker: 512 tokens in `model`'s
/// tree.
fn filled(trees: &LentTrees, model: &str) -> Arc<TokenTree> {
    let tree = trees.token_tree(model);
    for prompt in 0..8_u32 {
        let tokens: Vec<u32> = (prompt * 1_000..prompt * 1_000 + 64).collect();
        tree.insert_tokens(&tokens, "http://a:1");
    }
    assert_eq!(tree.total_token_size(), 512);
    tree
}

/// What one of `worded`'s texts counts in a string tree: its 64 chars
/// and 1,024 for the node it makes.
const TEXT_NODE: usize = 1_088;

/// Eight texts of 64 chars for one worker, none beginning as another:
/// eight nodes in `model`'s string tree.
fn worded(trees: &LentTrees, model: &str) -> Arc<StringTree> {
    let tree = trees.string_tree(model);
    for text in 0..8_u32 {
        tree.insert_text(&format!("{text}{}", "x".repeat(63)), "http://a:1");
    }
    assert_eq!(tree.total_char_size(), 8 * TEXT_NODE);
    tree
}

/// A size under the largest beside the longest cadence is held by no
/// pass, and one line at warn says so when the first token tree of that
/// size is lent: a string tree lent before it writes none. The line
/// names every `index` entry of the tree kind that states the two
/// numbers and no other: an entry of the hash kind is lent no tree.
/// The largest size beside that cadence asks for no pass, and writes
/// none.
#[test]
fn a_size_no_pass_holds_is_said_when_its_trees_are_lent() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    const LINE: &str = "are held to no size";
    let lender = |max_size: u64| {
        let mut stated = document(128, 1);
        let unheld = entry(max_size, u32::MAX);
        stated.index.insert("*".to_owned(), unheld.clone());
        stated.index.insert("roomy*".to_owned(), unheld);
        stated.index.insert("held*".to_owned(), entry(max_size, 1));
        let mut hashed = entry(max_size, u32::MAX);
        hashed.kind = IndexKind::Hash;
        stated.index.insert("hashed*".to_owned(), hashed);
        owner(stated)
    };
    lender(u64::MAX).token_tree(MODEL);
    assert!(
        !logs.contain(LINE),
        "the largest size leaves nothing to say"
    );

    let trees = lender(4_096);
    trees.string_tree(MODEL);
    assert!(!logs.contain(LINE), "a string tree takes no line");
    trees.token_tree(MODEL);
    assert!(logs.contain(LINE), "the first token tree takes the line");
    trees.token_tree("another");
    trees.token_tree("roomy-a");
    logs.assert(|lines: &[&str]| {
        let said: Vec<_> = lines.iter().filter(|line| line.contains(LINE)).collect();
        let warns = |line: &&&str| {
            line.contains("WARN")
                && line.contains(r#"index=["*", "roomy*"] max_size=4096 sweep_s=4294967295"#)
        };
        match said.as_slice() {
            [line] if warns(line) => Ok(()),
            _ => Err(format!("one line at warn for the four trees: {said:?}")),
        }
    });
}

/// A store that is let go sets its models' gauges no more: its pass
/// ended with it. The retirement sets each to nothing behind the drop:
/// the tokens, the chars and the tenants of a model's trees, and the
/// entries of a model's placement map.
#[test]
fn a_store_that_is_let_go_leaves_its_models_gauges_at_nothing() {
    use crate::observability::metrics::test_support::render_with_recorder;

    let mut start = document(1_000_000, 3_600);
    start.index.insert("hashed*".to_owned(), hashed(60, 3_600));
    let trees = owner(start.clone());
    filled(&trees, MODEL);
    worded(&trees, MODEL);
    let map = trees.placement_map("hashed-a");
    placed(&map, 1, "http://a:1", Instant::now());
    // A later document names neither store's numbers.
    let mut later = start;
    later.index.clear();
    trees.follow(later);
    let rendered = render_with_recorder(|| trees.retire());

    let at_nothing = |series: &str, labels: &[&str]| {
        rendered.lines().any(|line| {
            line.starts_with(&format!("{series}{{"))
                && labels.iter().all(|label| line.contains(label))
                && line.ends_with(" 0")
        })
    };
    let model = format!("model=\"{MODEL}\"");
    for (series, tree) in [
        ("smg_cache_tree_tokens", None),
        ("smg_cache_tree_chars", None),
        ("smg_cache_tree_tenants", Some("tree=\"token\"")),
        ("smg_cache_tree_tenants", Some("tree=\"string\"")),
    ] {
        let labels: Vec<&str> = [Some(model.as_str()), tree].into_iter().flatten().collect();
        assert!(
            at_nothing(series, &labels),
            "{series} {labels:?}:\n{rendered}"
        );
    }
    let mapped = ["model=\"hashed-a\""];
    assert!(
        at_nothing("smg_cache_placement_entries", &mapped),
        "{rendered}"
    );
}

/// The object answers a model's index and its block size as the
/// cache-event monitor behind it does: the monitor's own index, which
/// says it holds no block until an event stores one.
#[test]
fn the_monitors_index_and_block_size_are_read_through_the_one_object() {
    let monitor = Arc::new(KvEventMonitor::new());
    let index = Arc::new(KvIndex::chain());
    monitor.set_index(MODEL, Arc::clone(&index));
    monitor.set_block_size(MODEL, 4);
    let trees = owner(document(1_000, 0));
    let caches = EngineCaches::of(Some(monitor), cell(Some(trees)), false).expect("both");
    assert_eq!(caches.block_size(MODEL), Some(4));
    let empty = caches.index(MODEL).expect("the model's index");
    assert!(!empty.holds_a_block(), "no block yet");
    let worker = index.intern_worker("grpc://w1:9000").expect("a number");
    let block = StoredBlock {
        seq_hash: SequenceHash(1),
        content_hash: ContentHash(101),
    };
    let stored = index.apply_stored(worker, &[block], None, &mut WorkerBlocks::default());
    stored.expect("a block stored");
    let lent = caches.index(MODEL).expect("the model's index");
    assert!(std::ptr::addr_eq(Arc::as_ptr(&lent), Arc::as_ptr(&index)));
    assert!(caches.index("another").is_none());
    assert_eq!(caches.block_size("another"), None);
}

/// A hash `index` entry whose holders live `ttl_s` seconds, swept every
/// `sweep_s` seconds.
fn hashed(ttl_s: u32, sweep_s: u32) -> IndexSpec {
    let mut index = IndexSpec::default();
    index.kind = IndexKind::Hash;
    index.ttl_s = ttl_s;
    index.sweep_s = sweep_s;
    index
}

/// A prompt of 32 tokens no other `prompt` begins with.
fn head(prompt: u32) -> Vec<u32> {
    (prompt * 1_000..prompt * 1_000 + 32).collect()
}

/// Writes `worker` as a holder of `head(prompt)` at its boundary of 16
/// tokens, touched at `at`.
fn placed(map: &PlacementMap, prompt: u32, worker: &str, at: Instant) {
    let a_day = Duration::from_secs(86_400);
    record_in(
        map,
        None::<[u32; 2]>,
        &head(prompt),
        &[16],
        worker,
        at,
        a_day,
    );
}

/// Who `map` holds for `head(prompt)` at its boundary of 16 tokens,
/// sorted: every holder, whatever its age.
fn held(map: &PlacementMap, prompt: u32) -> Vec<String> {
    let key = (16, hash_token_head(None::<[u32; 2]>, &head(prompt)[..16]));
    let names = map.get(&key).map(|holders| {
        let mut names: Vec<String> = holders.iter().map(|h| h.worker_url.clone()).collect();
        names.sort();
        names
    });
    names.unwrap_or_default()
}

/// A store of placement maps at the longest cadence starts no sweep,
/// and one line at warn says so when its first map is lent. The line
/// names every `index` entry of the hash kind that states the store's
/// lifetime and that cadence, and no other: an entry of another
/// lifetime at that cadence has a store of its own, and an entry of
/// the tree kind of the store's own timing is not named. A store that
/// has a sweep writes none.
/// The lent token trees say a size no pass holds the same way
/// ([`a_size_no_pass_holds_is_said_when_its_trees_are_lent`]).
///
/// The classic policy starts no sweep of its own map at an interval of
/// zero and writes no line there
/// (`model_gateway/src/policies/cache_aware.rs`, `with_config`).
#[test]
fn a_store_no_sweep_bounds_is_said_when_its_first_map_is_lent() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    const LINE: &str = "No periodic sweep starts";
    let mut stated = document(1_000, 1);
    stated.index.insert("*".to_owned(), hashed(60, u32::MAX));
    stated
        .index
        .insert("lasting*".to_owned(), hashed(60, u32::MAX));
    stated
        .index
        .insert("longest*".to_owned(), hashed(90, u32::MAX));
    stated.index.insert("swept*".to_owned(), hashed(60, 1));
    stated.index.insert("longer*".to_owned(), hashed(90, 1));
    let mut tree = entry(1_000, u32::MAX);
    tree.ttl_s = 60;
    stated.index.insert("tree*".to_owned(), tree);
    let maps = owner(stated);
    maps.placement_map("swept-a");
    maps.placement_map("longer-a");
    assert!(!logs.contain(LINE), "a store with a sweep takes no line");
    maps.placement_map(MODEL);
    assert!(logs.contain(LINE), "the store's first map takes the line");
    maps.placement_map("another");
    maps.placement_map("lasting-a");
    logs.assert(|lines: &[&str]| {
        let said: Vec<_> = lines.iter().filter(|line| line.contains(LINE)).collect();
        let warns = |line: &&&str| {
            line.contains("WARN")
                && line.contains(r#"index=["*", "lasting*"] ttl_s=60 sweep_s=4294967295"#)
        };
        match said.as_slice() {
            [line] if warns(line) => Ok(()),
            _ => Err(format!("one line at warn for the three maps: {said:?}")),
        }
    });
}

/// A store's timer runs the classic policy's own size pass, through this
/// gateway's answer: a token tree is held to its `index` entry's size, and
/// a string tree to its own entry's size in the string tree's unit. An
/// answer that ran no pass would leave both over their size.
#[test]
fn a_stores_timer_holds_its_trees_to_size_by_the_classic_pass() {
    let trees = owner(document(128, 1));
    let small = filled(&trees, MODEL);
    let texts = owner(document(3_000, 1));
    let few = worded(&texts, MODEL);
    let until = Instant::now() + Duration::from_secs(20);
    let over = || small.total_token_size() > 128 || few.total_char_size() > 3_000;
    while over() && Instant::now() < until {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(small.total_token_size() <= 128, "the pass ran on its timer");
    let held = few.total_char_size();
    assert!(
        held <= 3_000 && held + TEXT_NODE > 3_000,
        "as many nodes as fit under the settings' size: {held}"
    );
}

/// A store's timer runs the classic policy's own sweep, through this
/// gateway's answer: a holder past its entry's lifetime leaves with its
/// key, and the same holder under a longer entry stays. An answer that
/// swept nothing would keep both.
#[test]
fn a_stores_timer_drops_a_holder_past_its_lifetime_by_the_classic_sweep() {
    let mut stated = document(1_000, 1);
    stated.index.insert("brief*".to_owned(), hashed(1, 1));
    stated.index.insert("long*".to_owned(), hashed(3_600, 1));
    let maps = owner(stated);
    let (brief, long) = (maps.placement_map("brief-a"), maps.placement_map("long-a"));
    let old = Instant::now().checked_sub(Duration::from_secs(60));
    let old = old.expect("a process a minute old");
    placed(&brief, 1, "http://a:1", old);
    placed(&long, 1, "http://a:1", old);
    let until = Instant::now() + Duration::from_secs(20);
    while !brief.is_empty() && Instant::now() < until {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(brief.is_empty(), "the sweep ran on its timer");
    assert_eq!(held(&long, 1), ["http://a:1"], "its own entry's lifetime");
}

/// A model named by the empty name is kept under the name the classic
/// policy keeps it under, by this gateway's answer of the unnamed model's
/// key: the two names are one tree of each kind and one placement map. An
/// answer of the empty name would keep two of each.
#[test]
fn the_empty_model_name_is_kept_under_the_classic_policys_name() {
    assert_eq!(Host.unnamed_key(), UNKNOWN_MODEL_ID);
    let trees = owner(document(1_000, 0));
    let unnamed = trees.token_tree("");
    assert!(Arc::ptr_eq(&unnamed, &trees.token_tree(UNKNOWN_MODEL_ID)));
    let words = trees.string_tree("");
    assert!(Arc::ptr_eq(&words, &trees.string_tree(UNKNOWN_MODEL_ID)));
    let map = trees.placement_map("");
    assert!(Arc::ptr_eq(&map, &trees.placement_map(UNKNOWN_MODEL_ID)));
}

/// The owner's two words that no ask and no event of the registry brings
/// are this gateway's lines, each at its level and from this module: an
/// owner made where no runtime is entered at debug, and a purge that
/// panicked at error. The first is the owner's own word, of an owner made
/// by this case. The second is said to this gateway's answer as the
/// owner's task says it: no pass of this gateway's panics.
#[test]
fn the_owners_other_words_are_this_gateways_lines_at_their_levels() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    drop(owner(document(1_000, 0)));
    Host.says(TreeWord::PurgePanicked);
    const LINES: [&str; 2] = [
        "DEBUG smg::policies::lent_trees: No runtime is entered: no task takes a worker that leaves out of the lent trees and placement maps",
        "ERROR smg::policies::lent_trees: A purge of the lent trees and placement maps panicked: no worker that leaves is taken out of them from here on",
    ];
    logs.assert(|lines: &[&str]| {
        let said = |words: &&str| lines.iter().filter(|line| line.ends_with(words)).count();
        match LINES.iter().map(said).collect::<Vec<_>>().as_slice() {
            [1, 1] => Ok(()),
            counts => Err(format!("one line each, read {counts:?}: {lines:?}")),
        }
    });
}

/// Events of the worker registry that the owner's task did not hear are
/// this gateway's line at warn, with their count. The owner is made on a
/// runtime, as the start makes it, so its task follows the case's
/// registry, and a burst of registrations overflows the registry's channel
/// before the task wakes. The count is the one a second listener of the
/// same events reads. The purge says the word on a blocking thread of the
/// runtime, which takes this case's subscriber for its life.
#[test]
fn events_that_went_unheard_are_this_gateways_line_with_their_count() {
    use tokio::sync::broadcast::error::TryRecvError;

    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let lines = tracing::dispatcher::get_default(Clone::clone);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .on_thread_start(move || std::mem::forget(tracing::dispatcher::set_default(&lines)))
        .build()
        .expect("a runtime");
    let registry = WorkerRegistry::new();
    let said = runtime.block_on(async {
        let trees = LentTrees::lend(&OnceLock::new(), &document(1_000, 0), 16, &registry);
        let mut witness = registry.subscribe_events();
        for wave in 0..1_500 {
            let worker = ready_worker(&format!("http://wave-{wave}:1"), MODEL);
            registry.register(worker).expect("a worker");
        }
        let Err(TryRecvError::Lagged(unheard)) = witness.try_recv() else {
            panic!("the burst must overflow the channel, or this case holds nothing");
        };
        let said = format!(" WARN smg::policies::lent_trees: {unheard} events of the worker registry went unheard: the lent trees are emptied and the placement maps lose every holder touched before this purge, and cache_aware fills them again from the requests that follow");
        let bound = Instant::now() + Duration::from_secs(30);
        while !logs.contain(&said) {
            assert!(Instant::now() < bound, "the owner's task never said its line");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        drop(trees);
        said
    });
    logs.assert(
        |lines: &[&str]| match lines.iter().filter(|line| line.ends_with(&said)).count() {
            1 => Ok(()),
            count => Err(format!("one line, read {count}: {lines:?}")),
        },
    );
}
