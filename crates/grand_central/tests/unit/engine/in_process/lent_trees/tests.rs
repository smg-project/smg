use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use kv_index::{hash_node_path, hash_token_head, record_in, StampKind};
use smg_worker::{
    registry::RemoteWorkerState, test_support::ready_worker, worker::WorkerStatus, UNKNOWN_MODEL_ID,
};

use super::*;
use crate::{
    document::{
        routing_settings::{PolicySettings, RoutingSettings},
        AppliedSpec,
    },
    engine::in_process::membership::tests::Registry as WorkerRegistry,
};

const MODEL: &str = "llama";

#[derive(Debug, Default)]
pub(in crate::engine::in_process) struct Host {
    let_go: Mutex<Vec<(String, Option<LentTree>)>>,
    said: Mutex<Vec<String>>,
    panics: AtomicBool,
    held: Mutex<Vec<usize>>,
    pause_sweep: Mutex<Option<(mpsc::SyncSender<()>, mpsc::Receiver<()>)>>,
}

impl Host {
    fn said(&self) -> Vec<String> {
        self.said.lock().clone()
    }
}

impl TreeHost for Host {
    fn hold_to_size(&self, trees: &ModelTrees, max_size: usize, ttl: Duration) {
        assert_eq!(ttl, Duration::from_secs(24 * 60 * 60), "a tree's default");
        self.held.lock().push(std::ptr::from_ref(trees).addr());
        trees.evict_string_trees(max_size, |_, _| {});
        trees.evict_token_trees(max_size, |_, _| {});
    }

    fn sweep(&self, maps: &ModelPlacements, ttl: Duration, now: Instant) {
        if let Some((entered, release)) = self.pause_sweep.lock().take() {
            let _ = entered.send(());
            let _ = release.recv();
        }
        assert!(
            !self.panics.load(Ordering::Relaxed),
            "a case's sweep that panics"
        );
        maps.sweep(ttl, now, |_, _| {});
    }

    fn tree_let_go(&self, model: &str, tree: LentTree) {
        self.let_go.lock().push((model.to_owned(), Some(tree)));
    }

    fn map_let_go(&self, model: &str) {
        self.let_go.lock().push((model.to_owned(), None));
    }

    fn unnamed_key(&self) -> &str {
        UNKNOWN_MODEL_ID
    }

    fn says(&self, word: TreeWord<'_>) {
        self.said.lock().push(format!("{word:?}"));
    }
}

type LentTrees = super::LentTrees<Host>;

type EngineCaches = super::EngineCaches<Monitor, Host>;

#[derive(Default)]
struct Monitor(Option<(&'static str, Arc<Quiet>, u32)>);

impl CacheIndexes for Monitor {
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>> {
        let (named, index, _) = self.0.as_ref()?;
        (*named == model).then(|| Arc::clone(index) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        let (named, _, size) = self.0.as_ref()?;
        (*named == model).then_some(*size)
    }
}

struct Quiet;

impl CacheIndex for Quiet {
    fn worker_number(&self, _: &str) -> Option<u32> {
        None
    }

    fn worker_blocks(&self, _: u32) -> usize {
        0
    }

    fn deepest_into(
        &self,
        _: &[u64],
        _: u32,
        _: &[u64],
        _: usize,
        _: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) {
        kept.clear();
    }
}

fn document(max_tree_size: usize, every_secs: u64) -> PolicySpec {
    let policy = PolicySettings::CacheAware {
        cache_threshold: 0.5,
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        balance_prefix_margin_tokens: 0,
        balance_uncached_credit: false,
        eviction_interval_secs: every_secs,
        max_tree_size,
        block_size: 16,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        cache_index: IndexKind::Tree,
        cache_ttl_secs: None,
        cache_boundaries: Vec::new(),
        selection_policy: None,
        selection_accounting_ttl_ms: 0,
    };
    let settings = RoutingSettings {
        policy,
        ..RoutingSettings::default()
    };
    settings.policy_document().expect("the settings' document")
}

fn owner(document: PolicySpec) -> LentTrees {
    LentTrees::of_document(Host::default(), document, 16)
}

fn cell(trees: Option<Arc<LentTrees>>) -> Arc<OnceLock<Arc<LentTrees>>> {
    Arc::new(trees.map_or_else(OnceLock::new, OnceLock::from))
}

fn entry(max_size: u64, sweep_s: u32) -> IndexSpec {
    IndexSpec {
        max_size,
        sweep_s,
        ..IndexSpec::default()
    }
}

fn sides(trees: &LentTrees, model: &str) -> [Arc<TokenTree>; 2] {
    [Kept::Prefills, Kept::Decodes].map(|side| trees.token_tree_of(model, side))
}

fn holds(trees: &LentTrees, model: &str, workers: &[&str]) -> bool {
    let named = |sizes: HashMap<String, usize>| {
        let mut held: Vec<String> = sizes
            .into_iter()
            .filter_map(|(worker, size)| (size > 0).then_some(worker))
            .collect();
        held.sort();
        held == workers
    };
    named(trees.token_tree(model).get_tenant_token_counts())
        && named(trees.string_tree(model).get_tenant_char_count())
        && sides(trees, model)
            .iter()
            .all(|side| named(side.get_tenant_token_counts()))
}

fn filled(trees: &LentTrees, model: &str) -> Arc<TokenTree> {
    fill(trees.token_tree(model))
}

fn fill(tree: Arc<TokenTree>) -> Arc<TokenTree> {
    for prompt in 0..8_u32 {
        let tokens: Vec<u32> = (prompt * 1_000..prompt * 1_000 + 64).collect();
        tree.insert_tokens(&tokens, "http://a:1");
    }
    assert_eq!(tree.total_token_size(), 512);
    tree
}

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
fn a_trees_page_is_the_documents_block_size() {
    let trees = LentTrees::of_document(Host::default(), document(1_000, 0), 8);
    assert_eq!(trees.token_tree(MODEL).page_size(), 8);
    assert_eq!(trees.token_tree("another").page_size(), 8);
}

#[test]
fn a_model_is_handed_one_tree() {
    let trees = owner(document(1_000, 0));
    let first = trees.token_tree(MODEL);
    assert!(Arc::ptr_eq(&first, &trees.token_tree(MODEL)));
    assert!(!Arc::ptr_eq(&first, &trees.token_tree("another")));
    let words = trees.string_tree(MODEL);
    assert!(Arc::ptr_eq(&words, &trees.string_tree(MODEL)));
    assert!(!Arc::ptr_eq(&words, &trees.string_tree("another")));
    let stores = trees.stores.lock();
    assert_eq!(stores.len(), 1, "one size and one cadence");
    let counts = &stores[0].trees;
    assert_eq!(
        (counts.token_tree_count(), counts.string_tree_count()),
        (2, 2)
    );
}

#[test]
fn the_empty_model_name_is_the_unknown_models_tree() {
    let trees = owner(document(1_000, 0));
    let unnamed = trees.token_tree("");
    assert!(Arc::ptr_eq(&unnamed, &trees.token_tree(UNKNOWN_MODEL_ID)));
    let words = trees.string_tree("");
    assert!(Arc::ptr_eq(&words, &trees.string_tree(UNKNOWN_MODEL_ID)));
    let stores = trees.stores.lock();
    let kept = stores[0].trees.token_tree(UNKNOWN_MODEL_ID);
    assert!(Arc::ptr_eq(&unnamed, &kept.expect("under the normal name")));
    assert!(stores[0].trees.token_tree("").is_none());
    let kept = stores[0].trees.string_tree(UNKNOWN_MODEL_ID);
    assert!(Arc::ptr_eq(&words, &kept.expect("under the normal name")));
    assert!(stores[0].trees.string_tree("").is_none());
}

#[test]
fn a_store_is_one_size_and_one_cadence() {
    let mut stated = document(128, 1);
    stated.index.clear();
    let trees = owner(stated.clone());
    trees.token_tree(MODEL);
    let unwritten = IndexSpec::default();
    {
        let stores = trees.stores.lock();
        assert_eq!(
            (stores[0].max_size, stores[0].sweep_s),
            (unwritten.max_size, unwritten.sweep_s),
            "no entry: the entry's defaults"
        );
    }

    stated.index.insert("slow*".to_owned(), entry(128, 2));
    stated.index.insert("fast*".to_owned(), entry(128, 1));
    let trees = owner(stated);
    let (slow, fast) = (trees.token_tree("slow-a"), trees.token_tree("fast-a"));
    assert!(!Arc::ptr_eq(&slow, &fast));
    trees.token_tree("slow-b");
    let stores = trees.stores.lock();
    let numbers: Vec<(u64, u32)> = stores
        .iter()
        .map(|store| (store.max_size, store.sweep_s))
        .collect();
    assert_eq!(numbers, [(128, 2), (128, 1)]);
    assert_eq!(stores[0].trees.token_tree_count(), 2, "both slow models");
}

fn worker_at(registry: &WorkerRegistry, url: &str) {
    registry
        .register(ready_worker(url, MODEL))
        .expect("a worker");
}

#[test]
fn a_removal_alone_asks_for_a_purge() {
    let registry = WorkerRegistry::new();
    let mut events = registry.subscribe_events();
    worker_at(&registry, "http://a:1");
    let id = registry.register_or_replace(ready_worker("http://a:1", MODEL));
    // One of the two differs from the status the worker stands at.
    for status in [WorkerStatus::NotReady, WorkerStatus::Ready] {
        registry.transition_status(&id, status);
    }
    registry.remove(&id).expect("the removal");

    let mut heard: Vec<(&str, Vec<String>)> = std::iter::from_fn(|| events.try_recv().ok())
        .map(|event| {
            let kind = match event {
                WorkerEvent::Registered { .. } => "a registration",
                WorkerEvent::Replaced { .. } => "a replacement",
                WorkerEvent::StatusChanged { .. } => "a status change",
                WorkerEvent::Removed { .. } => "a removal",
            };
            let mut left = Left::default();
            left.note(&event);
            assert_eq!(left.asks_for_a_purge(), !left.addresses.is_empty());
            (kind, left.addresses)
        })
        .collect();
    heard.sort_unstable();
    heard.dedup();
    let named = [
        ("a registration", vec![]),
        ("a removal", vec!["http://a:1".to_owned()]),
        ("a replacement", vec![]),
        ("a status change", vec![]),
    ];
    assert_eq!(heard, named);
    let unheard = Left {
        unheard: 1,
        ..Left::default()
    };
    assert!(unheard.asks_for_a_purge(), "events that went unheard");
    assert!(!Left::default().asks_for_a_purge());
}

const TEXT: &str = "a prompt of sixty-four chars, sent as text to the workers named.";

fn sent(trees: &LentTrees, model: &str, workers: &[&str]) {
    let tokens: Vec<u32> = (0..64).collect();
    let (tree, words) = (trees.token_tree(model), trees.string_tree(model));
    let [prefills, decodes] = sides(trees, model);
    for worker in workers {
        for tree in [&tree, &prefills, &decodes] {
            tree.insert_tokens(&tokens, worker);
        }
        words.insert_text(TEXT, worker);
    }
}

async fn until(what: &str, mut holds: impl FnMut() -> bool) {
    let bound = Instant::now() + Duration::from_secs(60);
    while !holds() {
        assert!(Instant::now() < bound, "the task never got to: {what}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

#[tokio::test]
async fn a_worker_the_registry_lost_is_taken_out_of_every_tree() {
    let mut stated = document(1_000, 0);
    let sized = entry(4_096, u32::MAX);
    stated.index.insert("another".to_owned(), sized);
    let trees = Arc::new(owner(stated));
    let registry = WorkerRegistry::new();
    worker_at(&registry, "http://a:1");
    worker_at(&registry, "http://b:1");
    registry.on_remote_worker_state(&RemoteWorkerState {
        worker_id: "a-peers".to_owned(),
        model_id: MODEL.to_owned(),
        url: "http://peer:1".to_owned(),
        health: true,
        version: 1,
        spec: Vec::new(),
    });
    let imported = registry.get_id_by_url("http://peer:1").expect("the import");
    let all = ["http://a:1", "http://b:1", "http://peer:1"];
    for model in [MODEL, "another"] {
        sent(&trees, model, &all);
    }
    assert_eq!(trees.stores.lock().len(), 2, "two sizes, two stores");
    trees.follow_removals(&registry, &Handle::current());

    let tombstone = registry.remove_remote(&imported);
    tombstone.expect("the removal a peer's tombstone makes");
    assert!(holds(&trees, MODEL, &all) && holds(&trees, "another", &all));
    let left = ["http://a:1", "http://b:1"];
    until("the purge behind a peer's tombstone", || {
        holds(&trees, MODEL, &left) && holds(&trees, "another", &left)
    })
    .await;

    registry.remove_by_url("http://b:1").expect("the removal");
    until("the purge behind a removal of this process's", || {
        holds(&trees, MODEL, &["http://a:1"]) && holds(&trees, "another", &["http://a:1"])
    })
    .await;
}

/// The three events wait together: the wake's first read hears another worker's registration, a
/// later read the removal.
#[tokio::test]
async fn a_worker_that_rejoins_under_its_address_starts_with_no_prompt() {
    let trees = Arc::new(owner(document(1_000, 0)));
    let registry = WorkerRegistry::new();
    worker_at(&registry, "http://a:1");
    worker_at(&registry, "http://b:1");
    sent(&trees, MODEL, &["http://a:1", "http://b:1"]);
    trees.follow_removals(&registry, &Handle::current());

    worker_at(&registry, "http://c:1");
    registry.remove_by_url("http://b:1").expect("the removal");
    worker_at(&registry, "http://b:1");
    until("the purge of the address that rejoined", || {
        holds(&trees, MODEL, &["http://a:1"])
    })
    .await;
    assert!(registry.get_by_url("http://b:1").is_some(), "it rejoined");
}

/// Events the task did not hear empty every tree: more events than the registry's channel holds
/// lose a removal's own event, so the rejoined worker and the one that stood throughout both start
/// with no prompt.
#[tokio::test]
async fn events_that_went_unheard_empty_every_tree() {
    let trees = Arc::new(owner(document(1_000, 0)));
    let registry = WorkerRegistry::new();
    let all = ["http://a:1", "http://b:1", "http://c:1"];
    for worker in all {
        worker_at(&registry, worker);
    }
    sent(&trees, MODEL, &all);
    trees.follow_removals(&registry, &Handle::current());

    let mut witness = registry.subscribe_events();
    registry.remove_by_url("http://b:1").expect("the removal");
    worker_at(&registry, "http://b:1");
    for wave in 0..1_500 {
        worker_at(&registry, &format!("http://wave-{wave}:1"));
    }
    registry.remove_by_url("http://c:1").expect("the removal");
    assert!(
        matches!(witness.try_recv(), Err(TryRecvError::Lagged(_))),
        "the burst must overflow the channel, or this case holds nothing"
    );
    let kept: Vec<WorkerEvent> = std::iter::from_fn(|| witness.try_recv().ok()).collect();
    let (last, waves) = kept.split_last().expect("the events that are kept");
    assert!(
        matches!(last, WorkerEvent::Removed { worker, .. } if worker.url() == "http://c:1"),
        "the third worker's removal is kept, and heard"
    );
    let of_a_wave = |event: &WorkerEvent| {
        let WorkerEvent::Registered { worker, .. } = event else {
            return false;
        };
        worker.url().starts_with("http://wave-")
    };
    assert!(
        waves.iter().all(of_a_wave),
        "an event that names the address would be heard, and purge it by its name"
    );
    let tree = trees.token_tree(MODEL);
    let listed = || {
        let mut listed: Vec<(String, usize)> = tree.get_tenant_token_counts().into_iter().collect();
        listed.sort();
        listed
    };
    let debited = ["http://a:1", "http://b:1"].map(|stands| (stands.to_owned(), 0));
    until("the trees emptied behind unheard events", || {
        listed() == debited
    })
    .await;
    let prompts = tree.iter_entries().filter(|(prompt, _)| !prompt.is_empty());
    assert_eq!(prompts.count(), 0, "no prompt is left");
    let words = trees.string_tree(MODEL);
    let listed = || {
        let mut listed: Vec<(String, usize)> = words.get_tenant_char_count().into_iter().collect();
        listed.sort();
        listed
    };
    until("the string trees emptied behind unheard events", || {
        listed() == debited
    })
    .await;
    let texts = words.iter_entries().filter(|(text, _)| !text.is_empty());
    assert_eq!(texts.count(), 0, "no text is left");
    for side in sides(&trees, MODEL) {
        let prompts = side.iter_entries().filter(|(prompt, _)| !prompt.is_empty());
        assert_eq!(prompts.count(), 0, "no prompt is left in a side's tree");
    }
    for stands in ["http://a:1", "http://b:1"] {
        assert!(registry.get_by_url(stands).is_some(), "{stands} stands");
    }
}

/// Pins a purge by name that left a prompt while dropping a worker's whole count behind its walk,
/// with a prompt written between the two.
#[test]
fn a_prompt_written_while_the_trees_are_emptied_stays_counted() {
    let trees = owner(document(1_000, 0));
    let tree = trees.token_tree(MODEL);
    let unheard = Left {
        unheard: 1,
        ..Left::default()
    };
    let written = AtomicUsize::new(0);
    thread::scope(|scope| {
        for writer in 0..2_u32 {
            let (tree, written) = (&tree, &written);
            scope.spawn(move || {
                for prompt in 0..20_000_u32 {
                    if written.load(Ordering::Relaxed) >= 2_000 {
                        break;
                    }
                    // 64 tokens no other prompt begins with.
                    let first = writer * 2_000_000 + prompt * 64;
                    let tokens: Vec<u32> = (first..first + 64).collect();
                    let worker = format!("http://{writer}-{}:1", prompt / 4);
                    tree.match_and_insert(&tokens, &worker);
                    written.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        while written.load(Ordering::Relaxed) < 2_000 {
            trees.forget_the_removed(&unheard);
        }
    });

    let counted = tree.get_tenant_token_counts();
    let mut left: HashMap<String, usize> = HashMap::new();
    let prompts = tree.iter_entries().filter(|(prompt, _)| !prompt.is_empty());
    for (prompt, workers) in prompts {
        assert_eq!(prompt.len(), 64, "a whole prompt, of one worker");
        assert_eq!(workers.len(), 1, "a whole prompt, of one worker");
        *left.entry(workers[0].0.to_string()).or_default() += 64;
    }
    for (worker, tokens) in left {
        let count = counted.get(&worker).copied().unwrap_or(0);
        assert!(
            count >= tokens,
            "{worker} holds {tokens} tokens, counted {count}"
        );
    }
}

#[tokio::test]
async fn the_task_ends_with_the_registry_or_the_trees() {
    let tasks = || Handle::current().metrics().num_alive_tasks();
    let registry = WorkerRegistry::new();
    let trees = Arc::new(owner(document(1_000, 0)));
    trees.follow_removals(&registry, &Handle::current());
    let alive = (tasks(), Arc::weak_count(&trees));
    assert_eq!(alive, (1, 1), "the task, and its own handle on the trees");
    drop(registry);
    until("its end with the registry", || tasks() == 0).await;
    assert_eq!(Arc::weak_count(&trees), 0);

    let registry = WorkerRegistry::new();
    trees.follow_removals(&registry, &Handle::current());
    drop(trees);
    worker_at(&registry, "http://a:1");
    assert_eq!(tasks(), 1, "it has yet to read the event");
    until("its end with the trees", || tasks() == 0).await;
}

#[test]
fn the_size_pass_holds_a_tree_to_its_index_entrys_size() {
    let mut stated = document(128, 1);
    let roomier = entry(256, 1);
    stated.index.insert("roomy*".to_owned(), roomier);
    let trees = owner(stated);
    let (small, large) = (filled(&trees, MODEL), filled(&trees, "roomy-a"));
    let [prefills, decodes] = sides(&trees, MODEL).map(fill);
    let mut worded_by = document(3_000, 1);
    worded_by.index.insert("roomy*".to_owned(), entry(6_000, 1));
    let texts = owner(worded_by);
    let (few, more) = (worded(&texts, MODEL), worded(&texts, "roomy-a"));
    let until = Instant::now() + Duration::from_secs(20);
    let over = || {
        small.total_token_size() > 128
            || prefills.total_token_size() > 128
            || decodes.total_token_size() > 128
            || large.total_token_size() > 256
            || few.total_char_size() > 3_000
            || more.total_char_size() > 6_000
    };
    while over() && Instant::now() < until {
        thread::sleep(Duration::from_millis(20));
    }
    assert!(small.total_token_size() <= 128, "the pass ran on its timer");
    let sided = (prefills.total_token_size(), decodes.total_token_size());
    assert!(
        sided.0 <= 128 && sided.1 <= 128,
        "each side's tree: {sided:?}"
    );
    let kept = large.total_token_size();
    assert!(kept <= 256 && kept > 128, "its own entry's size: {kept}");
    // Each string tree is held to its entry's size: as many nodes as fit, no node fewer.
    let (held, roomy) = (few.total_char_size(), more.total_char_size());
    let fits = |chars: usize, size: usize| chars <= size && chars + TEXT_NODE > size;
    assert!(fits(held, 3_000), "the settings' size: {held}");
    assert!(fits(roomy, 6_000), "its own entry's size: {roomy}");

    let unheld = owner(document(128, 0));
    unheld.token_tree(MODEL);
    let stores = unheld.stores.lock();
    assert!(
        stores[0]._size_pass.is_none(),
        "no pass at an interval of zero"
    );
}

#[test]
fn a_pass_hands_the_host_the_stores_own_map_and_then_each_sides() {
    let (trees, maps) = loop {
        let trees = owner(document(128, 1));
        trees.token_tree(MODEL);
        sides(&trees, MODEL);
        let maps = {
            let stores = trees.stores.lock();
            let sides = &stores[0].sides;
            [
                Arc::as_ptr(&stores[0].trees).addr(),
                std::ptr::from_ref(sides.prefills.get().expect("the prefills' map")).addr(),
                std::ptr::from_ref(sides.decodes.get().expect("the decodes' map")).addr(),
            ]
        };
        // A pass that ran ahead of a side's map handed the host fewer.
        if trees.host.held.lock().is_empty() {
            break (trees, maps);
        }
    };
    let until = Instant::now() + Duration::from_secs(20);
    let calls = loop {
        let held = trees.host.held.lock().clone();
        if let [first, second, third, fourth, ..] = held[..] {
            break [first, second, third, fourth];
        }
        assert!(Instant::now() < until, "two passes on the timer: {held:?}");
        thread::sleep(Duration::from_millis(20));
    };
    let [own, prefills, decodes] = maps;
    assert_eq!(calls, [own, prefills, decodes, own], "a pass, and the next");
}

#[test]
fn the_engine_is_lent_a_single_requests_trees_and_a_token_tree_a_side() {
    let trees = Arc::new(owner(document(1_000, 0)));
    let lent = cell(Some(Arc::clone(&trees)));
    let caches = EngineCaches::of(None, lent, false).expect("the trees");
    let single = caches.token_tree(MODEL, Phase::Single).expect("a tree");
    assert!(Arc::ptr_eq(&single, &trees.token_tree(MODEL)));
    let lent = caches.string_tree(MODEL, Phase::Single).expect("a tree");
    assert!(Arc::ptr_eq(&lent, &trees.string_tree(MODEL)));
    let side = |phase| caches.token_tree(MODEL, phase).expect("a side's tree");
    let (prefills, decodes) = (side(Phase::Prefill), side(Phase::Decode));
    assert!(!Arc::ptr_eq(&prefills, &decodes), "a tree a side");
    for (phase, tree) in [(Phase::Prefill, &prefills), (Phase::Decode, &decodes)] {
        assert!(!Arc::ptr_eq(tree, &single), "{phase:?}: its own tree");
        assert!(Arc::ptr_eq(tree, &side(phase)), "{phase:?}: the same again");
        assert_eq!(tree.page_size(), 16, "{phase:?}: the owner's page");
        assert!(caches.string_tree(MODEL, phase).is_none(), "{phase:?}");
    }
    fill(Arc::clone(&prefills));
    let others = (single.total_token_size(), decodes.total_token_size());
    assert_eq!(
        others,
        (0, 0),
        "the prefills' prompts are the prefills' alone"
    );
    assert!(caches.token_tree(MODEL, Phase::Encode).is_none());
    assert!(caches.string_tree(MODEL, Phase::Encode).is_none());
    assert!(caches.index(MODEL).is_none() && caches.block_size(MODEL).is_none());

    let monitor = Arc::new(Monitor::default());
    let caches = EngineCaches::of(Some(monitor), cell(None), false).expect("the monitor");
    assert!(caches.token_tree(MODEL, Phase::Single).is_none());
    assert!(caches.string_tree(MODEL, Phase::Single).is_none());
    assert!(EngineCaches::of(None, cell(None), false).is_none());
}

#[test]
fn a_sides_map_is_made_at_the_sides_first_ask() {
    let trees = Arc::new(owner(document(1_000, 0)));
    trees.token_tree(MODEL);
    trees.string_tree(MODEL);
    assert_eq!(trees.stores.lock()[0].sides.made().count(), 0);
    let lent = cell(Some(Arc::clone(&trees)));
    let caches = EngineCaches::of(None, lent, false).expect("the trees");
    assert!(caches.token_tree(MODEL, Phase::Encode).is_none());
    assert_eq!(trees.stores.lock()[0].sides.made().count(), 0);

    caches.token_tree(MODEL, Phase::Decode).expect("its tree");
    let stores = trees.stores.lock();
    assert_eq!(stores.len(), 1, "the model's own store");
    let sides = &stores[0].sides;
    assert!(sides.prefills.get().is_none(), "the prefills asked nothing");
    let decodes = sides.decodes.get().expect("the decodes' map");
    let counts = (decodes.token_tree_count(), decodes.string_tree_count());
    assert_eq!(counts, (1, 0), "one token tree");
    assert_eq!(stores[0].trees.token_tree_count(), 1, "the store's own");
}

#[test]
fn the_engines_object_reads_the_trees_a_later_document_lends() {
    let lent = cell(None);
    assert!(EngineCaches::of(None, Arc::clone(&lent), false).is_none());
    let caches = EngineCaches::of(None, Arc::clone(&lent), true).expect("a later document");
    assert!(caches.token_tree(MODEL, Phase::Single).is_none());
    assert!(caches.string_tree(MODEL, Phase::Single).is_none());

    let workers = WorkerRegistry::new();
    let first = document(1_000, 0);
    assert!(LentTrees::under(&lent, first.clone(), false, 16, &workers).is_none());
    assert!(lent.get().is_none(), "a document that reads none");
    assert!(LentTrees::under(&lent, first.clone(), true, 16, &workers).is_none());
    let trees = Arc::clone(lent.get().expect("the first document that reads them"));
    let asked = caches.token_tree(MODEL, Phase::Single).expect("a tree");
    assert!(Arc::ptr_eq(&asked, &trees.token_tree(MODEL)));
    let asked = caches.string_tree(MODEL, Phase::Single).expect("a tree");
    assert!(Arc::ptr_eq(&asked, &trees.string_tree(MODEL)));

    let mut second = first.clone();
    second.generation = first.generation + 1;
    let before = LentTrees::under(&lent, second.clone(), false, 16, &workers);
    assert_eq!(before, Some(first), "the document followed before");
    assert!(Arc::ptr_eq(lent.get().expect("one owner"), &trees));
    assert_eq!(trees.follows(), second.generation);
}

#[test]
fn a_models_trees_are_sized_by_the_document_in_force_at_the_ask() {
    let start = document(128, 1);
    let trees = owner(start.clone());
    let (plain, labelled) = (trees.token_tree("plain"), trees.token_tree(MODEL));
    let (plain_sides, labelled_sides) = (sides(&trees, "plain"), sides(&trees, MODEL));
    let mut later = start.clone();
    later.index.insert(MODEL.to_owned(), entry(64, 2));
    assert_eq!(trees.follow(later), start, "the document followed before");
    assert!(
        Arc::ptr_eq(&trees.token_tree("plain"), &plain),
        "its entry stands"
    );
    assert!(
        !Arc::ptr_eq(&trees.token_tree(MODEL), &labelled),
        "another store"
    );
    for (at, side) in sides(&trees, "plain").iter().enumerate() {
        assert!(Arc::ptr_eq(side, &plain_sides[at]), "its entry stands");
    }
    for (at, side) in sides(&trees, MODEL).iter().enumerate() {
        assert!(!Arc::ptr_eq(side, &labelled_sides[at]), "another store");
    }
    let stores = trees.stores.lock();
    let numbers: Vec<(u64, u32)> = stores
        .iter()
        .map(|store| (store.max_size, store.sweep_s))
        .collect();
    assert_eq!(numbers, [(128, 1), (64, 2)]);
}

fn stores_of(trees: &LentTrees) -> Vec<(u64, u32)> {
    let stores = trees.stores.lock();
    stores
        .iter()
        .map(|store| (store.max_size, store.sweep_s))
        .collect()
}

#[test]
fn the_stores_a_document_names_no_more_are_let_go_with_their_timers() {
    let start = document(128, 1);
    let trees = owner(start.clone());
    let labelled = trees.token_tree(MODEL);
    let mut later = start.clone();
    later.index.insert(MODEL.to_owned(), entry(64, 2));
    trees.follow(later.clone());
    let moved = trees.token_tree(MODEL);

    trees.retire();
    assert_eq!(stores_of(&trees), [(128, 1), (64, 2)]);
    let second = Arc::clone(&trees.stores.lock()[1].trees);
    assert_eq!(
        Arc::strong_count(&second),
        3,
        "the store, its timer's thread and this case"
    );

    trees.follow(start);
    trees.retire();
    assert_eq!(stores_of(&trees), [(128, 1)]);
    assert_eq!(
        Arc::strong_count(&second),
        1,
        "the store is gone and its timer's thread has ended"
    );
    assert!(
        Arc::ptr_eq(&trees.token_tree(MODEL), &labelled),
        "the store its entry names stands"
    );

    trees.follow(later);
    assert!(!Arc::ptr_eq(&trees.token_tree(MODEL), &moved));
    assert_eq!(stores_of(&trees), [(128, 1), (64, 2)]);
}

#[test]
fn a_changed_ttl_starts_new_trees() {
    let start = document(128, 3_600);
    let trees = owner(start.clone());
    let before = trees.token_tree(MODEL);
    let mut later = start;
    let ttl_s = 60;
    later.index.insert(
        MODEL.to_owned(),
        IndexSpec {
            ttl_s: Some(ttl_s),
            ..entry(128, 3_600)
        },
    );
    trees.follow(later);

    assert!(!Arc::ptr_eq(&trees.token_tree(MODEL), &before));
    let kept: Vec<_> = trees
        .stores
        .lock()
        .iter()
        .map(|store| store.ttl_s)
        .collect();
    assert!(kept.contains(&ttl_s), "{kept:?}");
}

#[test]
fn a_store_that_stays_is_emptied_of_the_model_that_left_it() {
    let start = document(1_000_000, 3_600);
    let trees = owner(start.clone());
    let (left, words) = (filled(&trees, MODEL), worded(&trees, MODEL));
    let (stays, unnamed) = (filled(&trees, "plain"), filled(&trees, ""));
    let left_sides = sides(&trees, MODEL).map(fill);
    let staying_sides = sides(&trees, "plain").map(fill);
    let paired = sides(&trees, "paired").map(fill);
    let mut later = start;
    later.index.insert(MODEL.to_owned(), entry(64, 3_600));
    later.index.insert("paired".to_owned(), entry(64, 3_600));
    let named = UNKNOWN_MODEL_ID.to_owned();
    later.index.insert(named, entry(64, 3_600));
    trees.follow(later);
    trees.retire();

    assert_eq!(stores_of(&trees), [(1_000_000, 3_600)], "the store stays");
    assert_eq!((left.total_token_size(), words.total_char_size()), (0, 0));
    let kept = (stays.total_token_size(), unnamed.total_token_size());
    assert_eq!(kept, (512, 512), "their entries are the store's still");
    let sizes = |sides: &[Arc<TokenTree>; 2]| sides.each_ref().map(|side| side.total_token_size());
    assert_eq!(sizes(&left_sides), [0, 0], "the model that left");
    assert_eq!(sizes(&staying_sides), [512, 512], "the model that stays");
    assert_eq!(sizes(&paired), [0, 0], "one whose sides alone asked");
    assert!(!Arc::ptr_eq(&trees.token_tree(MODEL), &left));
    assert!(Arc::ptr_eq(&trees.token_tree(""), &unnamed));
}

#[test]
fn an_ask_that_waits_for_the_stores_reads_the_document_in_force_behind_the_wait() {
    let mut start = document(128, 3_600);
    start.index.insert("hashed*".to_owned(), hashed(60, 3_600));
    let trees = Arc::new(owner(start.clone()));
    let mut later = start;
    later.index.insert(MODEL.to_owned(), entry(64, 3_600));
    later.index.insert("hashed*".to_owned(), hashed(30, 3_600));

    let held = (trees.stores.lock(), trees.placements.lock());
    let (for_tree, for_map) = (Arc::clone(&trees), Arc::clone(&trees));
    let asks = [
        thread::spawn(move || drop(for_tree.token_tree(MODEL))),
        thread::spawn(move || drop(for_map.placement_map("hashed-a"))),
    ];
    // Each ask stands at its stores' lock by now.
    thread::sleep(Duration::from_millis(200));
    trees.follow(later);
    drop(held);
    for ask in asks {
        ask.join().expect("the ask ends");
    }

    assert_eq!(stores_of(&trees), [(64, 3_600)]);
    let timed: Vec<(u32, u32)> = {
        let stores = trees.placements.lock();
        stores
            .iter()
            .map(|store| (store.ttl_s, store.sweep_s))
            .collect()
    };
    assert_eq!(timed, [(30, 3_600)]);
}

#[test]
fn the_owner_says_whether_a_block_size_is_its_page() {
    let start = document(128, 1);
    let trees = owner(start.clone());
    assert!(trees.pages_by(16));
    assert!(!trees.pages_by(64));
    trees.follow(sized(start, 64));
    assert!(trees.pages_by(64));
    assert!(!trees.pages_by(16));
}

fn sized(mut document: PolicySpec, tokens: u32) -> PolicySpec {
    document.view.block_size = Some(tokens);
    document
}

fn told(trees: &LentTrees) -> Vec<(String, Option<LentTree>)> {
    let mut let_go = trees.host.let_go.lock().clone();
    let_go.sort_by(|one, other| format!("{one:?}").cmp(&format!("{other:?}")));
    let_go
}

#[test]
fn a_follow_of_another_block_size_moves_the_page_and_the_retirement_lets_the_old_store_go() {
    let start = document(1_000_000, 3_600);
    let trees = owner(start.clone());
    let (before, words) = (filled(&trees, MODEL), worded(&trees, MODEL));
    fill(trees.token_tree_of(MODEL, Kept::Prefills));
    assert_eq!(before.page_size(), 16);

    let followed = trees.follow(sized(start.clone(), 64));
    assert_eq!(followed, start, "the document followed before");
    let moved = trees.token_tree(MODEL);
    assert_eq!((moved.page_size(), moved.total_token_size()), (64, 0));
    let side = trees.token_tree_of(MODEL, Kept::Prefills);
    assert_eq!((side.page_size(), side.total_token_size()), (64, 0));
    let reworded = trees.string_tree(MODEL);
    assert!(!Arc::ptr_eq(&reworded, &words), "the new store's");
    assert_eq!(reworded.total_char_size(), 0);
    assert_eq!(trees.stores.lock().len(), 2, "a follow lets nothing go");
    assert!(told(&trees).is_empty());

    trees.retire();
    assert_eq!(trees.stores.lock().len(), 1, "the store of the page before");
    assert!(Arc::ptr_eq(&trees.token_tree(MODEL), &moved));
    // In the order `told` sorts them: the model's string tree, then its
    // own token tree and its side's.
    let gone = [
        (MODEL.to_owned(), Some(LentTree::String)),
        (MODEL.to_owned(), Some(LentTree::Token)),
        (MODEL.to_owned(), Some(LentTree::Token)),
    ];
    assert_eq!(told(&trees), gone);
    // A store let go is not emptied: a table that still holds a tree of it
    // reads what the tree held.
    let kept = (before.total_token_size(), words.total_char_size());
    assert_eq!(kept, (512, 8 * TEXT_NODE));
}

#[test]
fn a_follow_back_from_another_block_size_finds_every_tree_with_its_prompts() {
    let start = document(1_000_000, 3_600);
    let trees = owner(start.clone());
    let (tokens, words) = (filled(&trees, MODEL), worded(&trees, MODEL));
    let side = fill(trees.token_tree_of(MODEL, Kept::Decodes));

    let followed = trees.follow(sized(start, 64));
    assert_eq!(trees.token_tree(MODEL).page_size(), 64);
    trees.follow(followed);
    trees.retire();

    assert!(trees.pages_by(16), "the page went back with its document");
    assert!(Arc::ptr_eq(&trees.token_tree(MODEL), &tokens));
    assert!(Arc::ptr_eq(&trees.string_tree(MODEL), &words));
    assert!(Arc::ptr_eq(
        &trees.token_tree_of(MODEL, Kept::Decodes),
        &side
    ));
    let held = (tokens.total_token_size(), side.total_token_size());
    assert_eq!(held, (512, 512));
    assert_eq!(words.total_char_size(), 8 * TEXT_NODE);
    assert_eq!(trees.stores.lock().len(), 1, "the refused page's store");
    assert_eq!(told(&trees), [(MODEL.to_owned(), Some(LentTree::Token))]);
}

fn sent_text(trees: &LentTrees, model: &str, text: &str) {
    let lent = trees.string_tree(model);
    lent.match_and_insert_with(text, |_| Some("http://a:1"));
}

fn taken(trees: &LentTrees) -> Vec<(String, u64)> {
    let mut taken = Vec::new();
    let left_out = trees.take_sent(|model, path_hash, worker| {
        assert_eq!(&**worker, "http://a:1");
        taken.push((model.to_owned(), path_hash));
    });
    assert_eq!(left_out, 0);
    taken.sort();
    taken
}

fn named(sent: &[(&str, &str)]) -> Vec<(String, u64)> {
    let named = |&(model, text): &(&str, &str)| (model.to_owned(), hash_node_path(text));
    let mut named: Vec<_> = sent.iter().map(named).collect();
    named.sort();
    named
}

#[test]
fn every_string_tree_keeps_what_is_sent_from_the_first_call_on() {
    let trees = owner(document(1_000_000, 3_600));
    let held = trees.string_tree(MODEL);
    sent_text(&trees, MODEL, "sent ahead of the call");
    assert!(taken(&trees).is_empty());
    trees.keep_sent();
    held.match_and_insert_with("a tree made ahead of it", |_| Some("http://a:1"));
    sent_text(&trees, "another", "a tree made behind it");
    let sent = [
        (MODEL, "a tree made ahead of it"),
        ("another", "a tree made behind it"),
    ];
    assert_eq!(taken(&trees), named(&sent));
    assert!(taken(&trees).is_empty(), "once");
}

#[test]
fn a_reload_beside_a_take_ends_the_old_tree_with_it_and_the_new_one_keeps_what_is_sent() {
    let start = document(1_000_000, 3_600);
    let trees = owner(start.clone());
    trees.keep_sent();
    for text in ["first", "second"] {
        sent_text(&trees, MODEL, text);
    }
    let old = Arc::downgrade(&trees.string_tree(MODEL));
    let mut taken_beside = Vec::new();
    trees.take_sent(|model, path_hash, _| {
        if taken_beside.is_empty() {
            trees.follow(sized(start.clone(), 64));
            trees.retire();
            sent_text(&trees, MODEL, "third");
        }
        taken_beside.push((model.to_owned(), path_hash));
    });
    taken_beside.sort();
    assert_eq!(taken_beside, named(&[(MODEL, "first"), (MODEL, "second")]));
    assert!(old.upgrade().is_none(), "nothing keeps the old tree");
    assert_eq!(taken(&trees), named(&[(MODEL, "third")]));
}

#[test]
fn a_model_whose_index_is_no_tree_has_no_dated_text_tree() {
    let mut stated = document(1_000, 0);
    stated.index.insert("hashed".to_owned(), hashed(180, 60));
    stated
        .index
        .insert("other".to_owned(), entry(512, u32::MAX));
    let trees = owner(stated);
    assert!(trees.dated_text_tree("hashed").is_none());
    assert!(trees.stores.lock().is_empty(), "no store for hash index");
    let _ = trees.string_tree("other");
    trees.stores.lock()[0]
        .trees
        .evict_idle(Duration::from_secs(60), Instant::now());
    let (clock, dated) = trees.dated_text_tree(MODEL).expect("a dated tree");
    assert!(Arc::ptr_eq(&dated, &trees.string_tree(MODEL)));
    let (other, own) = {
        let stores = trees.stores.lock();
        (stores[0].trees.stamp_clock(), stores[1].trees.stamp_clock())
    };
    assert_eq!(format!("{clock:?}"), format!("{own:?}"));
    assert_ne!(format!("{clock:?}"), format!("{other:?}"));
    let now = Instant::now();
    let old = clock.stamp(StampKind::String, 60, now);
    assert!(clock.idle_secs(StampKind::String, old, now) >= 60);
}

#[test]
fn take_sent_and_dated_text_tree_distinguish_empty_model_from_unnamed_key() {
    let mut stated = document(1_000, 0);
    stated
        .index
        .insert(UNKNOWN_MODEL_ID.to_owned(), entry(64, u32::MAX));
    let trees = owner(stated);
    trees.keep_sent();
    sent_text(&trees, "", "for-star");
    sent_text(&trees, UNKNOWN_MODEL_ID, "for-named");
    let star_tree = trees.string_tree("");
    let named_tree = trees.string_tree(UNKNOWN_MODEL_ID);
    assert!(!Arc::ptr_eq(&star_tree, &named_tree));

    let mut seen = Vec::new();
    assert_eq!(
        trees.take_sent(|model, hash, _| seen.push((model.to_owned(), hash))),
        0
    );
    seen.sort();
    assert_eq!(
        seen,
        named(&[("", "for-star"), (UNKNOWN_MODEL_ID, "for-named")])
    );
    for (model, hash) in &seen {
        let (_, tree) = trees
            .dated_text_tree(model)
            .expect("each drained model key resolves back to a dated tree");
        assert!(
            tree.insert_tenant_by_hash(*hash, "w-check"),
            "dated_text_tree({model:?}) must return the store that recorded the prompt"
        );
    }

    let mut hash_named = document(1_000, 0);
    hash_named
        .index
        .insert(UNKNOWN_MODEL_ID.to_owned(), hashed(180, 60));
    let trees = owner(hash_named);
    trees.keep_sent();
    sent_text(&trees, "", "only-star");
    let mut seen = Vec::new();
    assert_eq!(
        trees.take_sent(|model, hash, _| seen.push((model.to_owned(), hash))),
        0
    );
    assert_eq!(seen, named(&[("", "only-star")]));
    assert!(trees.dated_text_tree(UNKNOWN_MODEL_ID).is_none());
    let (_, tree) = trees
        .dated_text_tree("")
        .expect("empty model uses `*` tree");
    assert!(tree.insert_tenant_by_hash(seen[0].1, "w-check"));
}

#[test]
fn a_reload_that_swaps_empty_and_unnamed_stores_inside_take_sent_keeps_new_sends_under_their_own_key(
) {
    let spec = |star_size: u64, named_size: u64| {
        let mut doc = document(1_000, 0);
        doc.index.insert("*".to_owned(), entry(star_size, u32::MAX));
        doc.index
            .insert(UNKNOWN_MODEL_ID.to_owned(), entry(named_size, u32::MAX));
        doc
    };

    // Case 1: second store has only `"other"`; callback swaps sizes and creates `unknown` there.
    let trees = owner(spec(128, 64));
    trees.keep_sent();
    sent_text(&trees, UNKNOWN_MODEL_ID, "before-named");
    sent_text(&trees, "other", "before-other");
    assert_eq!(trees.stores.lock().len(), 2);
    let mut first = Vec::new();
    let mut reloaded = false;
    assert_eq!(
        trees.take_sent(|model, hash, _| {
            if !reloaded {
                reloaded = true;
                trees.follow(spec(64, 128));
                sent_text(&trees, UNKNOWN_MODEL_ID, "after-named");
            }
            first.push((model.to_owned(), hash));
        }),
        0
    );
    assert_eq!(
        trees.stores.lock().len(),
        2,
        "swapped send must reuse the second store rather than creating a third"
    );
    first.sort();
    assert_eq!(
        first,
        named(&[
            (UNKNOWN_MODEL_ID, "before-named"),
            ("other", "before-other")
        ])
    );
    let next = taken(&trees);
    assert_eq!(next, named(&[(UNKNOWN_MODEL_ID, "after-named")]));
    let (_, dated) = trees
        .dated_text_tree(UNKNOWN_MODEL_ID)
        .expect("swapped unnamed tree");
    assert!(dated.insert_tenant_by_hash(next[0].1, "w-check"));

    // Case 2: second store already has an `""` tree; callback swaps sizes and writes `unknown`.
    let trees = owner(spec(128, 64));
    trees.keep_sent();
    sent_text(&trees, UNKNOWN_MODEL_ID, "p0");
    sent_text(&trees, "", "p1");
    let mut first = Vec::new();
    let mut reloaded = false;
    assert_eq!(
        trees.take_sent(|model, hash, _| {
            if !reloaded {
                reloaded = true;
                trees.follow(spec(64, 128));
                sent_text(&trees, UNKNOWN_MODEL_ID, "p2");
            }
            first.push((model.to_owned(), hash));
        }),
        0
    );
    first.sort();
    assert_eq!(first, named(&[("", "p1"), (UNKNOWN_MODEL_ID, "p0")]));
    let next = taken(&trees);
    assert_eq!(next, named(&[(UNKNOWN_MODEL_ID, "p2")]));
    let (_, dated) = trees
        .dated_text_tree(UNKNOWN_MODEL_ID)
        .expect("swapped unnamed tree");
    assert!(dated.insert_tenant_by_hash(next[0].1, "w-check"));
}

#[test]
fn credit_skips_hash_and_rejected_without_creating_store_and_credits_known_hash() {
    let mut stated = document(1_000, 0);
    stated.index.insert("hashed".to_owned(), hashed(180, 60));
    let trees = owner(stated);
    let prompt = "creditable prefix";
    let h = hash_node_path(prompt);

    assert!(trees.credit((MODEL, h), "http://w1", || false));
    assert!(trees.credit(("hashed", h), "http://w1", || true));
    assert!(trees.stores.lock().is_empty(), "no store created");

    assert!(!trees.credit((MODEL, h), "http://w1", || true));
    trees.keep_sent();
    sent_text(&trees, MODEL, prompt);
    assert_eq!(trees.take_sent(|_, _, _| {}), 0);
    assert!(trees.credit((MODEL, h), "http://w2", || true));
    let found = trees.string_tree(MODEL).match_prefix_with_counts(prompt);
    assert!(found
        .matched_tenants
        .iter()
        .any(|w| w.as_ref() == "http://w2"));
}

#[test]
fn apply_repair_preserves_peer_ages_handles_missing_ages_and_allocates_no_store_on_reject() {
    let mut stated = document(1_000, 3_600);
    stated.index.insert("hashed".to_owned(), hashed(180, 60));
    let trees = owner(stated.clone());

    assert_eq!(
        trees.apply_repair("hashed", [("a", [("http://w1", Some(10))])], |_| true),
        0
    );
    assert_eq!(
        trees.apply_repair(MODEL, [("", [("http://w1", Some(10))])], |_| true),
        0
    );
    assert_eq!(
        trees.apply_repair(MODEL, [("a", [("http://w1", Some(10))])], |_| false),
        0
    );
    assert!(
        trees.stores.lock().is_empty(),
        "rejected repairs allocate no store"
    );

    // Dated store preserves peer age for Some(idle) and applies None (v1.18 peer without idle_secs).
    let applied = trees.apply_repair(
        MODEL,
        [
            ("aged", [("http://w1", Some(540))]),
            ("unaged", [("http://w2", None)]),
        ],
        |_| true,
    );
    assert_eq!(applied, 2);
    let (clock, tree) = trees.dated_text_tree(MODEL).expect("dated tree");
    let now = Instant::now();
    let age_of = |path: &str| {
        tree.iter_entries()
            .find(|(p, _)| p == path)
            .map(|(_, ts)| clock.idle_secs(StampKind::String, ts[0].1, now))
            .expect("entry present")
    };
    assert!(
        (540..=570).contains(&age_of("aged")),
        "aged: {}",
        age_of("aged")
    );
    assert!(age_of("unaged") <= 30, "unaged: {}", age_of("unaged"));
    assert!(trees.credit((MODEL, hash_node_path("unaged")), "http://w3", || true));

    // Reload mid-apply refreshes the cached store and clock cleanly.
    let mut switched = false;
    let applied = trees.apply_repair(
        MODEL,
        [
            ("before-reload", [("http://w1", Some(120))]),
            ("after-reload", [("http://w1", Some(240))]),
        ],
        |_| {
            if switched {
                trees.follow(sized(stated.clone(), 64));
            } else {
                switched = true;
            }
            true
        },
    );
    assert_eq!(applied, 2);
    assert_eq!(trees.stores.lock().len(), 2);
    let (_, newer_tree) = trees.dated_text_tree(MODEL).expect("new store");
    assert!(newer_tree.iter_entries().any(|(p, _)| p == "after-reload"));
}

#[test]
fn apply_repair_counts_entries_not_holders() {
    let trees = owner(document(1_000, 3_600));
    let applied = trees.apply_repair(
        MODEL,
        [
            ("shared", [("http://w1", Some(10)), ("http://w2", Some(20))]),
            (
                "partial",
                [("http://w1", Some(5)), ("http://skip", Some(5))],
            ),
            (
                "declined",
                [("http://skip", Some(5)), ("http://skip", Some(5))],
            ),
        ],
        |w| w != "http://skip",
    );
    assert_eq!(applied, 2, "count entries with at least one holder");
    let found = trees.string_tree(MODEL).match_prefix_with_counts("shared");
    assert_eq!(found.matched_tenants.len(), 2);
}

#[test]
fn forget_workers_serializes_with_credit_and_apply_repair() {
    let trees = Arc::new(owner(document(1_000, 3_600)));
    trees.keep_sent();
    sent_text(&trees, MODEL, "held");
    assert_eq!(trees.take_sent(|_, _, _| {}), 0);
    let h = hash_node_path("held");

    let mut purge_thread = None;
    let credited = trees.credit((MODEL, h), "http://w1", || {
        let (tx, rx) = mpsc::sync_channel(1);
        let t = Arc::clone(&trees);
        purge_thread = Some(thread::spawn(move || {
            t.forget_workers(&["http://w1"]);
            let _ = tx.send(());
        }));
        assert!(
            rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "forget_workers waits behind credit's purge lock"
        );
        true
    });
    assert!(credited);
    purge_thread.take().expect("spawned").join().expect("join");
    let found = trees.string_tree(MODEL).match_prefix_with_counts("held");
    assert!(
        !found
            .matched_tenants
            .iter()
            .any(|w| w.as_ref() == "http://w1"),
        "w1 purged after credit"
    );

    let applied = trees.apply_repair(MODEL, [("repaired", [("http://w1", Some(10))])], |_| {
        let (tx, rx) = mpsc::sync_channel(1);
        let t = Arc::clone(&trees);
        purge_thread = Some(thread::spawn(move || {
            t.forget_workers(&["http://w1"]);
            let _ = tx.send(());
        }));
        assert!(
            rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "forget_workers waits behind apply_repair's purge lock"
        );
        true
    });
    assert_eq!(applied, 1);
    purge_thread.take().expect("spawned").join().expect("join");
    assert!(
        !trees
            .string_tree(MODEL)
            .get_tenant_char_count()
            .contains_key("http://w1"),
        "w1 purged after apply_repair"
    );
}

#[test]
fn purge_walk_does_not_block_credit_or_apply_repair() {
    let mut stated = document(1_000, 3_600);
    stated.index.insert("hashed".to_owned(), hashed(180, 60));
    let trees = Arc::new(owner(stated));
    trees.keep_sent();
    sent_text(&trees, MODEL, "held");
    assert_eq!(trees.take_sent(|_, _, _| {}), 0);
    let _ = trees.placement_map("hashed");

    let (in_tx, in_rx) = mpsc::sync_channel(1);
    let (go_tx, go_rx) = mpsc::sync_channel(1);
    *trees.host.pause_sweep.lock() = Some((in_tx, go_rx));

    let t = Arc::clone(&trees);
    let purge = thread::spawn(move || {
        t.forget_the_removed(&Left {
            addresses: vec![],
            unheard: 1,
        });
    });
    in_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("purge reached host.sweep");

    let (done_tx, done_rx) = mpsc::sync_channel(1);
    let t2 = Arc::clone(&trees);
    let writer = thread::spawn(move || {
        let _ = t2.credit((MODEL, hash_node_path("held")), "http://w2", || true);
        let applied = t2.apply_repair(MODEL, [("fresh", [("http://w2", Some(5))])], |_| true);
        let _ = done_tx.send(applied);
    });
    let result = done_rx.recv_timeout(Duration::from_secs(10));
    let _ = go_tx.send(());
    purge.join().expect("purge ends");
    writer.join().expect("writer ends");
    assert_eq!(
        result.expect("credit and apply_repair complete while purge walks"),
        1
    );
}

#[test]
fn under_follows_document_when_another_caller_won_initialization() {
    let workers = Arc::new(WorkerRegistry::new());
    let mut initial = document(1_000, 3_600);
    initial.generation = 1;
    let mut next = document(500, 600);
    next.generation = 2;
    next.index.insert("hashed".to_owned(), hashed(180, 60));

    let cell = Arc::new(OnceLock::new());
    let (entered_tx, entered_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    let (c1, first) = (Arc::clone(&cell), initial);
    let lender = thread::spawn(move || {
        Arc::clone(c1.get_or_init(|| {
            entered_tx.send(()).expect("entered");
            release_rx.recv().expect("released");
            Arc::new(owner(first))
        }))
    });
    entered_rx.recv().expect("lender inside get_or_init");

    let (c2, w2, d2) = (Arc::clone(&cell), Arc::clone(&workers), next);
    let follower = thread::spawn(move || LentTrees::under(&c2, d2, true, 16, &w2));
    thread::sleep(Duration::from_millis(50));
    release_tx.send(()).expect("release");

    assert_eq!(
        follower.join().expect("under").map(|d| d.generation),
        Some(1)
    );
    let lent = lender.join().expect("lender");
    assert_eq!(lent.follows(), 2);
    assert!(lent.dated_text_tree("hashed").is_none());
}

#[test]
fn a_follow_of_the_block_size_in_force_keeps_every_tree() {
    let start = document(1_000_000, 3_600);
    assert_eq!(start.view.block_size, None, "the default, in no words");
    let trees = owner(start.clone());
    let (tokens, words) = (filled(&trees, MODEL), worded(&trees, MODEL));
    let side = fill(trees.token_tree_of(MODEL, Kept::Prefills));

    for later in [sized(start.clone(), 16), start] {
        trees.follow(later);
        trees.retire();
        assert!(trees.pages_by(16));
        assert!(Arc::ptr_eq(&trees.token_tree(MODEL), &tokens));
        assert!(Arc::ptr_eq(&trees.string_tree(MODEL), &words));
        assert!(Arc::ptr_eq(
            &trees.token_tree_of(MODEL, Kept::Prefills),
            &side
        ));
    }
    let held = (tokens.total_token_size(), side.total_token_size());
    assert_eq!(held, (512, 512));
    assert_eq!(words.total_char_size(), 8 * TEXT_NODE);
    assert_eq!(trees.stores.lock().len(), 1);
    assert!(told(&trees).is_empty());
}

#[test]
fn a_follow_reads_the_page_its_documents_applied_form_answers() {
    let unstated = document(128, 1);
    assert_eq!(unstated.view.block_size, None);
    for document in [sized(unstated.clone(), 64), unstated] {
        let applied = AppliedSpec::validate(&document).expect("the document validates");
        let trees = LentTrees::of_document(Host::default(), document.clone(), 8);
        assert!(trees.pages_by(8), "the page its maker was handed");
        trees.follow(document);
        assert!(trees.pages_by(applied.block_size()), "the document's own");
        assert!(!trees.pages_by(8));
    }
}

#[test]
fn under_a_standing_owner_the_page_is_the_documents_and_not_the_one_handed() {
    let workers = WorkerRegistry::new();
    let lent = cell(None);
    let first = document(1_000, 0);
    assert!(LentTrees::under(&lent, first.clone(), true, 8, &workers).is_none());
    let trees = Arc::clone(lent.get().expect("the first document that reads them"));
    assert!(trees.pages_by(8), "the make reads the page handed");

    let later = sized(first.clone(), 64);
    let before = LentTrees::under(&lent, later, false, 32, &workers);
    assert_eq!(before, Some(first), "the document followed before");
    assert!(trees.pages_by(64), "the document's own block size");
    assert_eq!(trees.token_tree(MODEL).page_size(), 64);
}

fn hashed(ttl_s: u32, sweep_s: u32) -> IndexSpec {
    IndexSpec {
        kind: IndexKind::Hash,
        ttl_s: Some(ttl_s),
        sweep_s,
        ..IndexSpec::default()
    }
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
fn a_model_is_handed_one_placement_map() {
    let mut stated = document(1_000, 0);
    stated.index.clear();
    stated.index.insert("slow*".to_owned(), hashed(60, 2));
    stated.index.insert("fast*".to_owned(), hashed(60, 1));
    let maps = owner(stated);
    let first = maps.placement_map(MODEL);
    assert!(Arc::ptr_eq(&first, &maps.placement_map(MODEL)));
    assert!(!Arc::ptr_eq(&first, &maps.placement_map("another")));
    let unnamed = maps.placement_map("");
    assert!(Arc::ptr_eq(&unnamed, &maps.placement_map(UNKNOWN_MODEL_ID)));
    let (slow, fast) = (maps.placement_map("slow-a"), maps.placement_map("fast-a"));
    assert!(!Arc::ptr_eq(&slow, &fast));
    maps.placement_map("slow-b");

    let stores = maps.placements.lock();
    let numbers: Vec<(u32, u32)> = stores
        .iter()
        .map(|store| (store.ttl_s, store.sweep_s))
        .collect();
    let unwritten = IndexSpec::default();
    let stated = [
        (unwritten.ttl_seconds(), unwritten.sweep_s),
        (60, 2),
        (60, 1),
    ];
    assert_eq!(numbers, stated);
    assert!(stores[0].maps.get("another").is_some());
    assert!(stores[0].maps.get(UNKNOWN_MODEL_ID).is_some() && stores[0].maps.get("").is_none());
    assert!(stores[1].maps.get("slow-a").is_some() && stores[1].maps.get("slow-b").is_some());
    assert!(stores.iter().all(|store| store._sweep.is_some()));
}

#[test]
fn the_sweep_holds_a_map_to_its_index_entrys_lifetime() {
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

    let mut unswept = document(1_000, 0);
    unswept
        .index
        .insert("brief*".to_owned(), hashed(1, u32::MAX));
    let unswept = owner(unswept);
    unswept.placement_map("brief-a");
    let stores = unswept.placements.lock();
    assert!(
        stores[0]._sweep.is_none(),
        "no sweep at the longest cadence"
    );
}

#[test]
fn a_worker_that_left_is_taken_out_of_every_placement_map() {
    let mut stated = document(1_000, 0);
    stated
        .index
        .insert("brief*".to_owned(), hashed(600, u32::MAX));
    let maps = owner(stated);
    let (one, other) = (maps.placement_map(MODEL), maps.placement_map("brief-a"));
    assert_eq!(maps.placements.lock().len(), 2, "two lifetimes, two stores");
    let now = Instant::now();
    for map in [&one, &other] {
        for worker in ["http://a:1", "http://b:1"] {
            placed(map, 1, worker, now);
        }
        placed(map, 2, "http://b:1", now);
    }

    let removed = Left {
        addresses: vec!["http://b:1".to_owned()],
        unheard: 0,
    };
    maps.forget_the_removed(&removed);
    for map in [&one, &other] {
        assert_eq!(held(map, 1), ["http://a:1"]);
        assert_eq!(map.len(), 1);
    }

    let later = Instant::now() + Duration::from_secs(60);
    placed(&one, 3, "http://c:1", later);
    let unheard = Left {
        unheard: 1,
        ..Left::default()
    };
    maps.forget_the_removed(&unheard);
    assert!(held(&one, 1).is_empty() && other.is_empty());
    assert_eq!(held(&one, 3), ["http://c:1"], "written behind the purge");
}

#[tokio::test]
async fn a_worker_the_registry_lost_leaves_the_placement_maps() {
    let maps = Arc::new(owner(document(1_000, 0)));
    let registry = WorkerRegistry::new();
    worker_at(&registry, "http://a:1");
    worker_at(&registry, "http://b:1");
    let map = maps.placement_map(MODEL);
    let now = Instant::now();
    placed(&map, 1, "http://a:1", now);
    placed(&map, 1, "http://b:1", now);
    maps.follow_removals(&registry, &Handle::current());

    registry.remove_by_url("http://b:1").expect("the removal");
    until("the purge of the placement maps", || {
        held(&map, 1) == ["http://a:1"]
    })
    .await;
}

#[test]
fn the_engine_is_lent_a_single_requests_placement_map_and_no_sides() {
    let maps = Arc::new(owner(document(1_000, 0)));
    let lent = cell(Some(Arc::clone(&maps)));
    let caches = EngineCaches::of(None, lent, false).expect("the maps");
    let lent = caches.placement_map(MODEL, Phase::Single).expect("a map");
    assert!(Arc::ptr_eq(&lent, &maps.placement_map(MODEL)));
    for side in [Phase::Prefill, Phase::Decode, Phase::Encode] {
        assert!(caches.placement_map(MODEL, side).is_none(), "{side:?}");
    }
    let monitor = Arc::new(Monitor::default());
    let caches = EngineCaches::of(Some(monitor), cell(None), false).expect("the monitor");
    assert!(caches.placement_map(MODEL, Phase::Single).is_none());
}

#[test]
fn a_models_placement_map_is_timed_by_the_document_in_force_at_the_ask() {
    let mut start = document(128, 1);
    start.index.clear();
    start.index.insert("*".to_owned(), hashed(60, 1));
    let maps = owner(start.clone());
    let (plain, labelled) = (maps.placement_map("plain"), maps.placement_map(MODEL));
    let mut later = start.clone();
    later.index.insert(MODEL.to_owned(), hashed(30, 1));
    assert_eq!(maps.follow(later), start, "the document followed before");
    assert!(
        Arc::ptr_eq(&maps.placement_map("plain"), &plain),
        "its entry stands"
    );
    assert!(
        !Arc::ptr_eq(&maps.placement_map(MODEL), &labelled),
        "another store"
    );
    let stores = maps.placements.lock();
    let numbers: Vec<(u32, u32)> = stores
        .iter()
        .map(|store| (store.ttl_s, store.sweep_s))
        .collect();
    assert_eq!(numbers, [(60, 1), (30, 1)]);
}

#[test]
fn the_placement_maps_a_document_names_no_more_are_let_go_with_their_sweeps() {
    let mut start = document(128, 1);
    start.index.clear();
    start.index.insert("*".to_owned(), hashed(60, 1));
    let maps = owner(start.clone());
    let mut later = start.clone();
    later.index.insert(MODEL.to_owned(), hashed(30, 1));
    maps.follow(later);
    maps.placement_map(MODEL);
    let second = Arc::clone(&maps.placements.lock()[0].maps);
    assert_eq!(
        Arc::strong_count(&second),
        3,
        "the store, its sweep's thread and this case"
    );

    maps.follow(start);
    maps.retire();
    assert!(maps.placements.lock().is_empty());
    assert_eq!(
        Arc::strong_count(&second),
        1,
        "the store is gone and its sweep's thread has ended"
    );
}

#[test]
fn a_store_of_maps_that_stays_is_emptied_of_the_model_that_left_it() {
    let mut start = document(128, 1);
    start.index.clear();
    start.index.insert("*".to_owned(), hashed(60, 3_600));
    let maps = owner(start.clone());
    let (left, stays) = (maps.placement_map(MODEL), maps.placement_map("plain"));
    let now = Instant::now();
    placed(&left, 1, "http://a:1", now);
    placed(&stays, 1, "http://a:1", now);
    let mut later = start;
    later.index.insert(MODEL.to_owned(), hashed(30, 3_600));
    maps.follow(later);
    maps.retire();

    assert_eq!(maps.placements.lock().len(), 1, "the store stays");
    assert!(left.is_empty(), "the model left the store");
    assert_eq!(held(&stays, 1), ["http://a:1"]);
    assert!(!Arc::ptr_eq(&maps.placement_map(MODEL), &left));
}

#[test]
fn a_size_no_pass_holds_is_said_to_the_host_when_its_trees_are_lent() {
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
    let largest = lender(u64::MAX);
    largest.token_tree(MODEL);
    assert!(
        largest.host.said().is_empty(),
        "the largest size leaves nothing to say"
    );

    let trees = lender(4_096);
    trees.string_tree(MODEL);
    assert!(trees.host.said().is_empty(), "a string tree takes no word");
    trees.token_tree(MODEL);
    assert_eq!(trees.host.said().len(), 1, "the first token tree takes it");
    trees.token_tree("another");
    trees.token_tree("roomy-a");
    let said = [r#"NoSizePass { index: ["*", "roomy*"], max_size: 4096, sweep_s: 4294967295 }"#];
    assert_eq!(trees.host.said(), said, "one word for the four trees");

    let sided = lender(4_096);
    sides(&sided, MODEL);
    assert_eq!(sided.host.said(), said, "a side's first tree takes it");
    sided.token_tree(MODEL);
    assert_eq!(sided.host.said().len(), 1, "said once a store");
}

#[test]
fn a_store_no_sweep_bounds_is_said_to_the_host_when_its_first_map_is_lent() {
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
    assert!(
        maps.host.said().is_empty(),
        "a store with a sweep takes no word"
    );
    maps.placement_map(MODEL);
    assert_eq!(maps.host.said().len(), 1, "the store's first map takes it");
    maps.placement_map("another");
    maps.placement_map("lasting-a");
    let said = [r#"NoSweep { index: ["*", "lasting*"], ttl_s: 60, sweep_s: 4294967295 }"#];
    assert_eq!(maps.host.said(), said, "one word for the three maps");
    assert_eq!(maps.placements.lock().len(), 3, "a store a timing");
}

#[test]
fn a_store_that_is_let_go_is_told_to_the_host_by_tree_and_by_map() {
    let mut start = document(1_000_000, 3_600);
    start.index.insert("hashed*".to_owned(), hashed(60, 3_600));
    let trees = owner(start.clone());
    filled(&trees, MODEL);
    worded(&trees, MODEL);
    for side in sides(&trees, MODEL) {
        fill(side);
    }
    filled(&trees, "tokens-alone");
    fill(trees.token_tree_of("a-side-alone", Kept::Decodes));
    let map = trees.placement_map("hashed-a");
    placed(&map, 1, "http://a:1", Instant::now());
    let mut later = start;
    later.index.clear();
    trees.follow(later);
    trees.retire();
    assert!(stores_of(&trees).is_empty() && trees.placements.lock().is_empty());

    let mut let_go = trees.host.let_go.lock().clone();
    let_go.sort_by(|one, other| format!("{one:?}").cmp(&format!("{other:?}")));
    let told = [
        ("a-side-alone".to_owned(), Some(LentTree::Token)),
        ("hashed-a".to_owned(), None),
        (MODEL.to_owned(), Some(LentTree::String)),
        (MODEL.to_owned(), Some(LentTree::Token)),
        (MODEL.to_owned(), Some(LentTree::Token)),
        (MODEL.to_owned(), Some(LentTree::Token)),
        ("tokens-alone".to_owned(), Some(LentTree::Token)),
    ];
    assert_eq!(let_go, told);
}

#[test]
fn the_hosts_index_and_block_size_are_read_through_the_one_object() {
    let index = Arc::new(Quiet);
    let monitor = Arc::new(Monitor(Some((MODEL, Arc::clone(&index), 4))));
    let trees = Arc::new(owner(document(1_000, 0)));
    let caches = EngineCaches::of(Some(monitor), cell(Some(Arc::clone(&trees))), false);
    let caches = caches.expect("both");
    assert_eq!(caches.block_size(MODEL), Some(4));
    let lent = caches.index(MODEL).expect("the model's index");
    assert!(std::ptr::addr_eq(Arc::as_ptr(&lent), Arc::as_ptr(&index)));
    assert!(caches.index("another").is_none());
    assert_eq!(caches.block_size("another"), None);

    let caches = EngineCaches::of(None, cell(Some(trees)), false).expect("the trees");
    assert!(caches.index(MODEL).is_none() && caches.block_size(MODEL).is_none());
}

#[test]
fn an_owner_made_off_a_runtime_tells_its_host_that_no_task_follows() {
    let lent = cell(None);
    let workers = WorkerRegistry::new();
    let trees = LentTrees::lend(&lent, &document(1_000, 0), 16, &workers);
    assert_eq!(trees.host.said(), ["NoRuntime"]);
    let again = LentTrees::lend(&lent, &document(1_000, 0), 16, &workers);
    assert!(Arc::ptr_eq(&trees, &again), "one owner a cell");
    assert_eq!(trees.host.said(), ["NoRuntime"], "said where it was made");

    let runtime = tokio::runtime::Builder::new_current_thread().build();
    let runtime = runtime.expect("a runtime");
    let _entered = runtime.enter();
    let followed = LentTrees::lend(&cell(None), &document(1_000, 0), 16, &workers);
    assert!(followed.host.said().is_empty());
}

#[tokio::test]
async fn events_that_went_unheard_are_told_to_the_host_with_their_count() {
    let trees = Arc::new(owner(document(1_000, 0)));
    let registry = WorkerRegistry::new();
    worker_at(&registry, "http://a:1");
    sent(&trees, MODEL, &["http://a:1"]);
    trees.follow_removals(&registry, &Handle::current());
    let mut witness = registry.subscribe_events();
    for wave in 0..1_500 {
        worker_at(&registry, &format!("http://wave-{wave}:1"));
    }
    let Err(TryRecvError::Lagged(lost)) = witness.try_recv() else {
        panic!("the burst must overflow the channel, or this case holds nothing");
    };
    until("the purge behind unheard events", || {
        holds(&trees, MODEL, &[])
    })
    .await;
    assert_eq!(trees.host.said(), [format!("Unheard {{ events: {lost} }}")]);
}

#[tokio::test]
async fn a_purge_that_panicked_is_told_to_the_host_and_ends_the_task() {
    let tasks = || Handle::current().metrics().num_alive_tasks();
    let mut stated = document(1_000, 0);
    stated.index.insert("*".to_owned(), hashed(60, u32::MAX));
    let trees = Arc::new(owner(stated));
    trees.placement_map(MODEL);
    let registry = WorkerRegistry::new();
    trees.follow_removals(&registry, &Handle::current());
    trees.host.panics.store(true, Ordering::Relaxed);
    for wave in 0..1_500 {
        worker_at(&registry, &format!("http://wave-{wave}:1"));
    }
    until("the task's end behind its purge", || tasks() == 0).await;
    let said = trees.host.said();
    assert_eq!(said.last().map(String::as_str), Some("PurgePanicked"));
    assert_eq!(
        said.len(),
        3,
        "no sweep, the unheard events, the panic: {said:?}"
    );
}

#[test]
fn forget_workers_purges_flushed_workers_across_trees_sides_and_placement_maps() {
    let mut stated = document(1_000, 0);
    stated
        .index
        .insert("other*".to_owned(), entry(2_000, u32::MAX));
    stated
        .index
        .insert("brief*".to_owned(), hashed(600, u32::MAX));
    let trees = owner(stated);
    sent(&trees, MODEL, &["http://ok:1", "http://fail:1"]);
    sent(&trees, "other-a", &["http://ok:1", "http://fail:1"]);
    let (map_a, map_b) = (trees.placement_map(MODEL), trees.placement_map("brief-a"));
    let now = Instant::now();
    for map in [&map_a, &map_b] {
        placed(map, 1, "http://ok:1", now);
        placed(map, 1, "http://fail:1", now);
        placed(map, 2, "http://ok:1", now);
    }

    trees.forget_workers::<&str>(&[]);
    assert!(holds(&trees, MODEL, &["http://fail:1", "http://ok:1"]));
    assert!(holds(&trees, "other-a", &["http://fail:1", "http://ok:1"]));
    assert_eq!(held(&map_a, 1), ["http://fail:1", "http://ok:1"]);
    assert_eq!(held(&map_b, 1), ["http://fail:1", "http://ok:1"]);

    trees.forget_workers(&["http://ok:1"]);
    assert!(holds(&trees, MODEL, &["http://fail:1"]));
    assert!(holds(&trees, "other-a", &["http://fail:1"]));
    for map in [&map_a, &map_b] {
        assert_eq!(held(map, 1), ["http://fail:1"]);
        assert!(held(map, 2).is_empty());
        assert_eq!(map.len(), 1);
    }

    sent(&trees, MODEL, &["http://ok:1"]);
    placed(&map_a, 2, "http://ok:1", now);
    assert!(holds(&trees, MODEL, &["http://fail:1", "http://ok:1"]));
    assert_eq!(held(&map_a, 2), ["http://ok:1"]);
}
