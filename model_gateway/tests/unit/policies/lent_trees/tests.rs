use std::{
    sync::{Arc, OnceLock},
    thread,
};

use kv_index::{
    hash_token_head, record_in, ContentHash, PlacementMap, SequenceHash, StoredBlock, TokenTree,
    Tree as StringTree,
};
use openai_protocol::{model_card::ModelCard, UNKNOWN_MODEL_ID};
use smg_grand_central::{
    document::{IndexKind, IndexSpec, PolicySpec},
    engine::CacheIndexes,
};
use smg_worker::{
    identity::basic::Worker,
    test_support::{no_health_check, ready_worker},
};

use super::*;
use crate::{
    app_context::AppContext,
    config::{types::PolicyConfig, RouterConfig},
    kv_events::index_backend::{KvIndex, WorkerBlocks},
    routers::{
        common::{
            placement::{select_single, PlacementInputs, Stated},
            snapshot::{RoutingPool, WorkerRegistry},
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const MODEL: &str = "llama";

fn document(max_tree_size: usize, every_secs: u64) -> PolicySpec {
    let config = RouterConfig {
        policy: PolicyConfig::cache_aware(0.5, 32, 1.1, every_secs, max_tree_size),
        ..RouterConfig::default()
    };
    config.policy_document().expect("the settings' document")
}

/// Calls to this helper run outside a runtime, so no task follows the registry.
fn owner(document: PolicySpec) -> Arc<LentTrees> {
    LentTrees::lend(&OnceLock::new(), &document, 16, &WorkerRegistry::new())
}

fn cell(trees: Option<Arc<LentTrees>>) -> Arc<OnceLock<Arc<LentTrees>>> {
    Arc::new(trees.map_or_else(OnceLock::new, OnceLock::from))
}

fn entry(max_size: u64, sweep_s: u32) -> IndexSpec {
    let mut index = IndexSpec::default();
    index.max_size = max_size;
    index.sweep_s = sweep_s;
    index
}

fn filled(trees: &LentTrees, model: &str) -> Arc<TokenTree> {
    let tree = trees.token_tree(model);
    for prompt in 0..8_u32 {
        let tokens: Vec<u32> = (prompt * 1_000..prompt * 1_000 + 64).collect();
        tree.insert_tokens(&tokens, "http://a:1");
    }
    assert_eq!(tree.total_token_size(), 512);
    tree
}

/// The string tree counts 64 characters plus 1,024 for the node each text creates.
const TEXT_NODE: usize = 1_088;

fn worded(trees: &LentTrees, model: &str) -> Arc<StringTree> {
    let tree = trees.string_tree(model);
    for text in 0..8_u32 {
        tree.insert_text(&format!("{text}{}", "x".repeat(63)), "http://a:1");
    }
    assert_eq!(tree.total_char_size(), 8 * TEXT_NODE);
    tree
}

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

fn hashed(ttl_s: u32, sweep_s: u32) -> IndexSpec {
    let mut index = IndexSpec::default();
    index.kind = IndexKind::Hash;
    index.ttl_s = Some(ttl_s);
    index.sweep_s = sweep_s;
    index
}

fn head(prompt: u32) -> Vec<u32> {
    (prompt * 1_000..prompt * 1_000 + 32).collect()
}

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

fn held(map: &PlacementMap, prompt: u32) -> Vec<String> {
    let key = (16, hash_token_head(None::<[u32; 2]>, &head(prompt)[..16]));
    let names = map.get(&key).map(|holders| {
        let mut names: Vec<String> = holders.iter().map(|h| h.worker_url.clone()).collect();
        names.sort();
        names
    });
    names.unwrap_or_default()
}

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
    tree.ttl_s = Some(60);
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

fn serving(url: &str, cards: Vec<ModelCard>) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url).models(cards);
    Arc::new(worker.health_config(no_health_check()).build())
}

/// The tree names the workers of its deepest match alone, so one that serves the model no more
/// would hide the holder of the prompt's start.
#[tokio::test]
async fn a_worker_that_drops_a_model_in_place_hides_no_worker_that_serves_it() {
    a_worker_replaced_by_one_of(ModelCard::new("n")).await;
}

/// The registry keeps the name for the model that has it as its id.
#[tokio::test]
async fn a_worker_that_keeps_a_model_as_an_alias_hides_no_worker_that_serves_it() {
    a_worker_replaced_by_one_of(ModelCard::new("n").with_alias(MODEL)).await;
}

async fn a_worker_replaced_by_one_of(card: ModelCard) {
    let [held, drops, idle] = ["http://held:1", "http://drops:1", "http://idle:1"];
    let mut config = RouterConfig {
        policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 1 << 20),
        grand_central: true,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    let context = AppContext::from_config(config, 30, None, None).await;
    let context = context.expect("a context");
    let (workers, policies) = (&context.worker_registry, &context.policy_registry);
    for url in [held, idle, drops] {
        let worker = serving(url, vec![ModelCard::new(MODEL)]);
        workers.register(worker).expect("a worker");
    }
    let tree = policies
        .lent_trees()
        .expect("lent trees")
        .string_tree(MODEL);
    let prompts = [0, 1, 2, 3, 4, 5, 6, 7].map(|at| {
        let start = format!("{at} {}", "a system prompt. ".repeat(12));
        let turn = format!("{start} and a turn");
        tree.insert_text(&start, held);
        tree.insert_text(&turn, drops);
        turn
    });

    let id = workers.get_id_by_url(drops).expect("its id");
    assert!(workers.replace(&id, serving(drops, vec![card])));
    let bound = Instant::now() + Duration::from_secs(60);
    while tree
        .get_tenant_char_count()
        .get(drops)
        .is_some_and(|&size| size > 0)
    {
        assert!(Instant::now() < bound, "the trees' task never purged");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let sent = prompts.each_ref().map(|turn| {
        let inputs = PlacementInputs {
            text: Some(turn),
            ..PlacementInputs::default()
        };
        let pool = RoutingPool::HttpRegular;
        let placed = select_single(
            workers,
            policies,
            MODEL,
            pool,
            None,
            inputs,
            Stated::nothing,
        );
        placed.expect("a worker").into_worker().url().to_owned()
    });
    assert_eq!(sent, [held; 8], "the holder of each start");
}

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

/// Overflow the channel before the owner's task wakes so both listeners miss the same events.
#[test]
fn events_that_went_unheard_are_this_gateways_line_with_their_count() {
    use tokio::sync::broadcast::error::TryRecvError;

    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .on_thread_start(logs.on_thread_start())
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
