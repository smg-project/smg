//! The cases of the owner of the lent trees and placement maps. Each runs
//! over a case's own host, whose pass and sweep are the index crate's own
//! with no series, and over the worker crate's own registry.

use std::{
    collections::HashMap,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    thread,
    time::{Duration, Instant},
};

use kv_index::{hash_token_head, record_in};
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

/// A case's host. Its pass and its sweep are the index crate's own, which
/// write no series. Its key is the worker crate's name of the empty id. It
/// keeps what the owner let go and what it said. The cases of a pair's
/// sides inside the owner's trees make their owner over it too.
#[derive(Debug, Default)]
pub(in crate::engine::in_process) struct Host {
    /// Each tree and map a retirement let go: the model, with the tree's
    /// kind, or none for a map.
    let_go: Mutex<Vec<(String, Option<LentTree>)>>,
    /// Each word the owner said, in its debug form.
    said: Mutex<Vec<String>>,
    /// Whether a sweep panics: a case's purge that panics.
    panics: AtomicBool,
    /// Each map of trees a size pass handed the host, by its address, in
    /// the order of the calls.
    held: Mutex<Vec<usize>>,
}

impl Host {
    /// The words the owner said so far.
    fn said(&self) -> Vec<String> {
        self.said.lock().clone()
    }
}

impl TreeHost for Host {
    fn hold_to_size(&self, trees: &ModelTrees, max_size: usize) {
        self.held.lock().push(std::ptr::from_ref(trees).addr());
        trees.evict_string_trees(max_size, |_, _| {});
        trees.evict_token_trees(max_size, |_, _| {});
    }

    fn sweep(&self, maps: &ModelPlacements, ttl: Duration, now: Instant) {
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

/// The owner over a case's host.
type LentTrees = super::LentTrees<Host>;

/// The engine's one object over a case's host and a stand-in for a host's
/// indexes of cache events.
type EngineCaches = super::EngineCaches<Monitor, Host>;

/// A stand-in for a host's indexes of cache events: one model's index and
/// block size, or none.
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

/// An index of cache events that holds no worker and names nobody.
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

/// The document the routing settings mean under `cache_aware` with a
/// tree held to `max_tree_size` tokens by a pass every `every_secs`
/// seconds.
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
        cache_ttl_secs: 180,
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

/// The owner under `document`, at pages of 16 tokens.
fn owner(document: PolicySpec) -> LentTrees {
    LentTrees::of_document(Host::default(), document, 16)
}

/// A cell of lent trees that holds `trees`, or nothing.
fn cell(trees: Option<Arc<LentTrees>>) -> Arc<OnceLock<Arc<LentTrees>>> {
    Arc::new(trees.map_or_else(OnceLock::new, OnceLock::from))
}

/// An `index` entry of `max_size` tokens trimmed every `sweep_s`
/// seconds.
fn entry(max_size: u64, sweep_s: u32) -> IndexSpec {
    IndexSpec {
        max_size,
        sweep_s,
        ..IndexSpec::default()
    }
}

/// The token trees lent for `model` at the two sides of its pair, the
/// prefills' first.
fn sides(trees: &LentTrees, model: &str) -> [Arc<TokenTree>; 2] {
    [Kept::Prefills, Kept::Decodes].map(|side| trees.token_tree_of(model, side))
}

/// Whether each of `model`'s two trees and each of its pair's two sides'
/// holds a prompt for `workers` and for no other worker: one a tree lists
/// at no size holds none.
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

/// Eight prompts of 64 tokens for one worker: 512 tokens in `model`'s
/// tree.
fn filled(trees: &LentTrees, model: &str) -> Arc<TokenTree> {
    fill(trees.token_tree(model))
}

/// [`filled`] for a tree in hand: a side's.
fn fill(tree: Arc<TokenTree>) -> Arc<TokenTree> {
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

/// A tree's page is the block size the owner was made with: the
/// document's, as the start reads it.
#[test]
fn a_trees_page_is_the_documents_block_size() {
    let trees = LentTrees::of_document(Host::default(), document(1_000, 0), 8);
    assert_eq!(trees.token_tree(MODEL).page_size(), 8);
    assert_eq!(trees.token_tree("another").page_size(), 8);
}

/// A model is handed one tree of each kind, at its first ask and at
/// every later one, and another model another. The two trees of a model
/// stand in one store.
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

/// A model named by the empty name is kept under the name the classic
/// policy keeps it under, so the two names are one tree.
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

/// A model the document writes no `index` entry for takes the entry's
/// own defaults, and a store is one size and one cadence: two entries
/// of one size and two cadences are two stores, each with its pass.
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

/// Registers a worker at `url` that serves [`MODEL`].
fn worker_at(registry: &WorkerRegistry, url: &str) {
    registry
        .register(ready_worker(url, MODEL))
        .expect("a worker");
}

/// Of the registry's events a removal alone asks for a purge, and it
/// names the address that left: a registration, a replacement and a
/// status change take no worker away.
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

/// A text of 64 chars, as a prompt sent as text.
const TEXT: &str = "a prompt of sixty-four chars, sent as text to the workers named.";

/// One prompt of 64 tokens sent to each of `workers` in `model`'s token
/// tree and in the tree of each side of its pair, and one text of 64 chars
/// in its string tree.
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

/// Waits for the task that follows the registry to get to `holds`.
async fn until(what: &str, mut holds: impl FnMut() -> bool) {
    let bound = Instant::now() + Duration::from_secs(60);
    while !holds() {
        assert!(Instant::now() < bound, "the task never got to: {what}");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// A worker the registry lost is taken out of every tree, whichever
/// model's it is and whichever size its store is held to. It leaves the
/// trees whichever way it left the registry: by a mesh peer's word,
/// which runs no step of a removal here, or by this process's removal.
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

/// A worker a removal named leaves the trees whether or not a worker is
/// registered under its address again by the purge: the one that
/// rejoins starts with no prompt. The three events wait together here.
/// The wake's first read hears another worker's registration, a later
/// read of the same wake hears the removal, and the purge finds the
/// address registered.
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

/// Events the task did not hear empty every tree. More events than the
/// registry's channel holds, the task never run between them, lose a
/// removal's own event to every listener, and the registration under
/// its address behind it: no event that is kept names that address.
/// The worker that rejoined starts with no prompt, and so does the one
/// that stood throughout, as nothing heard tells the two apart. Each
/// is debited what left and stays listed: no count is dropped whole.
/// A third worker's removal is the last event, so it is kept and heard
/// in the same wake: that address leaves the tree's list too.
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
    // The purge by name runs behind the eviction: the list is waited
    // for, and the prompts are gone by then.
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
    // The root's own entry lists the addresses, and is no prompt.
    let prompts = tree.iter_entries().filter(|(prompt, _)| !prompt.is_empty());
    assert_eq!(prompts.count(), 0, "no prompt is left");
    // The string tree is emptied by the same purge, behind the token
    // tree: each worker that stands is listed at no chars.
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
    // Each side's tree was emptied ahead of the string trees, by the same
    // purge: no prompt is left in one.
    for side in sides(&trees, MODEL) {
        let prompts = side.iter_entries().filter(|(prompt, _)| !prompt.is_empty());
        assert_eq!(prompts.count(), 0, "no prompt is left in a side's tree");
    }
    for stands in ["http://a:1", "http://b:1"] {
        assert!(registry.get_by_url(stands).is_some(), "{stands} stands");
    }
}

/// A prompt a request writes while the trees are emptied stays counted
/// to its worker. Two threads write prompts by the engine's own call,
/// four to a worker, and the trees are emptied again and again until
/// 2,000 are written. No prompt that is left then is one its worker's
/// count lacks. A purge by name left such a prompt while it dropped a
/// worker's whole count behind its walk, with a prompt written between
/// the two.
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
    // The root's own entry lists the addresses, and is no prompt.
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

/// The task holds the trees weakly, and nothing of the registry but its
/// events: it ends with the registry, and at the first event after the
/// trees are gone.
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

/// The size pass holds a model's tree to the size of the model's own
/// `index` entry, on that entry's timer: the settings' numbers under the
/// document the settings mean, and a narrower entry's for the models it
/// names. The same pass holds a model's string tree to its entry's size,
/// in the string tree's own unit. A node counts 1,024 beside its chars
/// there, so the string trees stand under a document of their own, whose
/// two sizes lie some nodes apart. The pass goes over each side's map of
/// a store too: the tree of a model's prefills and the tree of its decodes
/// are held to the model's size, each on its own. The settings' interval
/// of zero runs no pass.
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
    // The other entry's pass ran too, and cut its tree to its own size.
    let kept = large.total_token_size();
    assert!(kept <= 256 && kept > 128, "its own entry's size: {kept}");
    // Each string tree is held to its own entry's size: as many nodes
    // as fit under it, and no node fewer.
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

/// One pass hands the host each map of a store once: the store's own,
/// then the prefills', then the decodes'. A host that keeps a tree's size
/// by its model's name alone so reads the map of the decodes last. The
/// case reads a store's first calls, where its three maps stood before
/// any pass ran: one pass, and the first call of the next.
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

/// The engine is lent the two trees of a single request's model, the
/// owner's own. Each side of a pair is lent a token tree of its own, of
/// the owner's page: not the single requests' tree and not the other
/// side's, so a prompt written for one stands in no other. A side is lent
/// no string tree, and an encode request nothing. Where no owner stands
/// the engine is lent none.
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
    // No monitor stands behind this object: no index and no block size.
    assert!(caches.index(MODEL).is_none() && caches.block_size(MODEL).is_none());

    let monitor = Arc::new(Monitor::default());
    let caches = EngineCaches::of(Some(monitor), cell(None), false).expect("the monitor");
    assert!(caches.token_tree(MODEL, Phase::Single).is_none());
    assert!(caches.string_tree(MODEL, Phase::Single).is_none());
    assert!(EngineCaches::of(None, cell(None), false).is_none());
}

/// A side's map of trees is made at the side's first ask, in the model's
/// own store. An owner whose single requests alone ask keeps no side's
/// map, so its pass goes over the store's own map and no other. The
/// decodes' first ask makes the decodes' map, of token trees alone, and
/// not the prefills'.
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

/// The engine's object reads the trees through their cell: none while
/// the cell is empty, and the owner's once a document put in force
/// filled it. Over an empty cell the object is made only where a later
/// document can fill it. A document that reads no sent prefix makes no
/// owner, and the first that reads them makes it. An owner that stands
/// follows the next document and answers the one before.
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

/// The owner sizes a model's trees by the model's `index` entry of the
/// document in force at the ask. Behind a document that follows, a model
/// whose entry stands as it stood is handed the tree it had. A model
/// the new document writes an entry of its own for is handed the tree
/// of that entry's store, and so is each side of its pair.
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

/// The numbers of the owner's stores of trees, in the order they were
/// made: each store's size and cadence.
fn stores_of(trees: &LentTrees) -> Vec<(u64, u32)> {
    let stores = trees.stores.lock();
    stores
        .iter()
        .map(|store| (store.max_size, store.sweep_s))
        .collect()
}

/// A controller's pushed spec can write a model's `index` entry anew.
/// Behind its apply the owner lets go of each store the document in
/// force names no more. The store leaves the owner, and its timer's
/// thread ends: the thread held the store's trees, and nothing but the
/// case holds them behind it. A store an entry still names stays, and a
/// model that goes back to numbers it had starts from an empty tree.
#[test]
fn the_stores_a_document_names_no_more_are_let_go_with_their_timers() {
    let start = document(128, 1);
    let trees = owner(start.clone());
    let labelled = trees.token_tree(MODEL);
    let mut later = start.clone();
    later.index.insert(MODEL.to_owned(), entry(64, 2));
    trees.follow(later.clone());
    let moved = trees.token_tree(MODEL);

    // The document in force names both stores: none is let go.
    trees.retire();
    assert_eq!(stores_of(&trees), [(128, 1), (64, 2)]);
    let second = Arc::clone(&trees.stores.lock()[1].trees);
    assert_eq!(
        Arc::strong_count(&second),
        3,
        "the store, its timer's thread and this case"
    );

    // The first document is in force again: it names the second no more.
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

    // Under the second entry again the model starts from a tree made anew.
    trees.follow(later);
    assert!(!Arc::ptr_eq(&trees.token_tree(MODEL), &moved));
    assert_eq!(stores_of(&trees), [(128, 1), (64, 2)]);
}

/// A store that stays, for the models that take it still, is emptied
/// of what it held for a model that left it: both of that model's
/// trees and the tree of each side of its pair. A model that takes the
/// store still keeps its prompts. So does the unnamed model, kept under
/// a name whose own entry now states other numbers: the empty name's
/// entry is the store's still. A model whose sides alone asked for a
/// tree, as a model that a gateway serves by pairs alone, leaves the
/// store the same way: it is found by its sides' maps.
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
    // Each side's tree with its model's: emptied, or kept.
    let sizes = |sides: &[Arc<TokenTree>; 2]| sides.each_ref().map(|side| side.total_token_size());
    assert_eq!(sizes(&left_sides), [0, 0], "the model that left");
    assert_eq!(sizes(&staying_sides), [512, 512], "the model that stays");
    assert_eq!(sizes(&paired), [0, 0], "one whose sides alone asked");
    // The model is handed the tree of its new entry's store.
    assert!(!Arc::ptr_eq(&trees.token_tree(MODEL), &left));
    assert!(Arc::ptr_eq(&trees.token_tree(""), &unnamed));
}

/// An ask reads its model's entry under the lock of its stores. So an
/// ask that waits for that lock while a later document comes in force
/// is handed a tree by that document. It makes no store by the numbers
/// it would have read ahead of the wait, which a retirement behind the
/// wait has let go by then. A placement map is asked the same way.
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

/// The owner answers whether a block size is its page in force: the page
/// it was made with, and behind a follow the block size of the document
/// followed.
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

/// `document` with a stated block size of `tokens`.
fn sized(mut document: PolicySpec, tokens: u32) -> PolicySpec {
    document.view.block_size = Some(tokens);
    document
}

/// What the host was told of the trees and maps let go, in one order.
fn told(trees: &LentTrees) -> Vec<(String, Option<LentTree>)> {
    let mut let_go = trees.host.let_go.lock().clone();
    let_go.sort_by(|one, other| format!("{one:?}").cmp(&format!("{other:?}")));
    let_go
}

/// A document that follows can state another block size: a controller's
/// pushed spec does. The page moves with the follow. A model asked behind
/// it is handed trees of the store of the new page, made empty, and so is
/// a side of its pair. A follow lets nothing go: the store of the page
/// before stands until the retirement, which lets it go whole and tells
/// the host each tree of both kinds. A string tree takes no page, and
/// goes with the store it stood in.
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

/// The way back behind a refused apply. A host puts the trees under a
/// document ahead of its apply, and back under the one they followed
/// where the engine refuses it. Behind a follow of another block size and
/// a follow of the document answered, the page is the first document's
/// again. Every tree is the tree it was, with its prompts, and the
/// retirement keeps it. The one store an ask made under the refused page
/// is the retirement's to let go.
#[test]
fn a_follow_back_from_another_block_size_finds_every_tree_with_its_prompts() {
    let start = document(1_000_000, 3_600);
    let trees = owner(start.clone());
    let (tokens, words) = (filled(&trees, MODEL), worded(&trees, MODEL));
    let side = fill(trees.token_tree_of(MODEL, Kept::Decodes));

    let followed = trees.follow(sized(start, 64));
    // A table read ahead of the refusal is handed a tree of that page.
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

/// A document that follows with the block size in force moves no page,
/// whether it states that size or states none. Every tree is the tree it
/// was, with its prompts, in the one store, and the retirement lets
/// nothing go.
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

/// A follow reads the page as its document's applied form answers the
/// block size: the stated size, and the default where a document states
/// none. The owner's maker is handed its page beside its document, and an
/// owner made with a page that is not its document's block size has it
/// moved by its first follow, of the same document even.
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

/// `under` reads its `page` where it makes the owner and nowhere else. An
/// owner that stands follows the document, and its page is the document's
/// own block size: whatever page the call names, and whether the document
/// reads the prefixes sent to each worker or reads none.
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

/// A hash `index` entry whose holders live `ttl_s` seconds, swept every
/// `sweep_s` seconds.
fn hashed(ttl_s: u32, sweep_s: u32) -> IndexSpec {
    IndexSpec {
        kind: IndexKind::Hash,
        ttl_s,
        sweep_s,
        ..IndexSpec::default()
    }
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

/// A model is handed one placement map, at its first ask and at every
/// later one, and another model another. The empty name is the unknown
/// model's, as it is for a tree. A store is one lifetime and one
/// cadence: two entries of one lifetime and two cadences are two
/// stores, each with its sweep, and a model the document writes no
/// entry for takes the entry's own defaults.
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
    let stated = [(unwritten.ttl_s, unwritten.sweep_s), (60, 2), (60, 1)];
    assert_eq!(numbers, stated);
    // The unwritten entry's store holds the three models asked first,
    // and the slow entry's both slow models.
    assert!(stores[0].maps.get("another").is_some());
    assert!(stores[0].maps.get(UNKNOWN_MODEL_ID).is_some() && stores[0].maps.get("").is_none());
    assert!(stores[1].maps.get("slow-a").is_some() && stores[1].maps.get("slow-b").is_some());
    assert!(stores.iter().all(|store| store._sweep.is_some()));
}

/// The sweep holds a model's map to the lifetime of the model's own
/// `index` entry, on that entry's timer: a holder past it leaves with
/// its key, and the same holder under a longer entry stays. The
/// settings' interval of zero runs no sweep, as it runs no size pass.
///
/// The classic policy sweeps its own map by the index crate's same call
/// on its own timer, and runs none at an interval of zero.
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

/// A worker a removal named leaves every placement map, whichever
/// lifetime its store is of, and no other worker does. Events that went
/// unheard empty every map of the holders written before the purge: a
/// holder a request writes behind the purge's instant stays.
///
/// The classic policy takes a removed worker out of its own map by the
/// store's same call.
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
        // A key that loses its last holder leaves with it.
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

/// The task that follows the registry takes a worker it lost out of
/// the placement maps, as it takes it out of the trees.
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

/// The engine is lent the placement map of a single request's model,
/// the owner's own, and none for a pair's side or an encode request.
/// Where no owner stands it is lent none.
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

/// The owner times a model's placement map by the model's `index`
/// entry of the document in force at the ask, as it sizes its trees.
/// Behind a document that follows, a model whose entry stands as it
/// stood is handed the map it had. A model the new document writes
/// another lifetime for is handed the map of that entry's store.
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

/// The stores of placement maps are let go as the stores of trees are:
/// a store whose lifetime and cadence the document in force names no
/// more leaves the owner, and its sweep's thread ends with it.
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

/// A store of placement maps that stays is emptied of the map of a
/// model that left it, as a store of trees is. A model that takes the
/// store still keeps its holders.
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

/// A size under the largest beside the longest cadence is held by no
/// pass, and the host is told so once, when the first token tree of that
/// size is lent: a string tree lent before it says nothing. The word
/// names every `index` entry of the tree kind that states the two
/// numbers and no other: an entry of the hash kind is lent no tree.
/// The largest size beside that cadence asks for no pass, and says
/// nothing.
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

    // A side's tree is a token tree of the store: where it is the store's
    // first it takes the word, and the single requests' tree says no more.
    let sided = lender(4_096);
    sides(&sided, MODEL);
    assert_eq!(sided.host.said(), said, "a side's first tree takes it");
    sided.token_tree(MODEL);
    assert_eq!(sided.host.said().len(), 1, "said once a store");
}

/// A store of placement maps at the longest cadence starts no sweep, and
/// the host is told so once, when the store's first map is lent. The word
/// names every `index` entry of the hash kind that states the store's
/// lifetime and that cadence, and no other: an entry of another lifetime
/// at that cadence has a store of its own, and an entry of the tree kind
/// of the store's own timing is not named. A store that has a sweep says
/// nothing.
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
    tree.ttl_s = 60;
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

/// A store that is let go sets its models' gauges no more: its pass ended
/// with it. The retirement tells the host of each tree it kept, with the
/// tree's kind, and of each placement map: a model's token tree, its
/// string tree, and another model's map, and nothing of a kind a model
/// never had. A tree of a pair's side is told as its model's token tree:
/// the host keeps a tree's size by the model's name. So a model that had
/// its own token tree and one for each side is told of a token tree three
/// times.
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
    // A later document names neither store's numbers.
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

/// The object answers a model's index and its block size as the host's
/// indexes of cache events behind it do: the host's own index, by its
/// pointer, and nothing for a model the host keeps none for. Where the
/// host keeps no such indexes the object answers neither.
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

/// An owner made where no runtime is entered starts no task, and tells its
/// host so, once. One made on a runtime says nothing.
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

/// Events the task did not hear are told to the host with their count, by
/// the purge that empties the trees for them.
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

/// A purge that panics is the task's last, and the host is told so. The
/// case's host panics in the sweep a purge runs behind unheard events.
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
