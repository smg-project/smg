use std::{
    collections::BTreeSet,
    ops::Deref,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use kv_index::{
    hash_node_path, ModelPlacements, ModelTrees, PlacementMap, StampClock, StampKind, TenantId,
    TokenTree, Tree as StringTree,
};
use parking_lot::Mutex;
use smg_worker::{
    periodic_task::PeriodicTask,
    registry::{event::WorkerEvent, Generation, WorkerRegistry},
};
use tokio::{
    runtime::Handle,
    sync::broadcast::error::{RecvError, TryRecvError},
};

use super::overlap::{CacheIndex, CacheIndexes};
use crate::{
    document::spec::{IndexKind, IndexSpec, PolicySpec},
    engine::view::Phase,
    policies::cache_aware::Gates,
};

/// A pass runs on its store's timer thread; the owner asks the key and says its words with no
/// store lock held, though peer writes ask the key under `purge`, so the host calls nothing of
/// the owner from an answer.
pub trait TreeHost: Send + Sync + 'static {
    /// One pass over `trees`: what no request used for `ttl` goes, then each token tree is held to
    /// `max_size` tokens and each string tree to that size in its own unit, as the classic policy's
    /// own pass.
    fn hold_to_size(&self, trees: &ModelTrees, max_size: usize, ttl: Duration);

    /// One sweep over every placement map of `maps`, one store's: a holder touched more than `ttl`
    /// before `now` is dropped, and a key left with none goes with it.
    fn sweep(&self, maps: &ModelPlacements, ttl: Duration, now: Instant);

    /// Told when a retirement lets go of the store that kept `model`'s tree of kind `tree`
    /// ([`LentTrees::retire`]): the host sets what it keeps of that tree's size to nothing.
    fn tree_let_go(&self, model: &str, tree: LentTree);

    /// Told when a retirement lets go of the store that kept `model`'s placement map: the host
    /// sets what it keeps of that map's size to nothing.
    fn map_let_go(&self, model: &str);

    /// Asked again at each ask for the empty id, so answer one key for the owner's life: a key
    /// answered two ways stands in two trees.
    fn unnamed_key(&self) -> &str;

    /// What the owner of the lent trees did or could not do: the host says `word` in its own
    /// words, at the level it chooses.
    fn says(&self, word: TreeWord<'_>);
}

/// Which of a model's two lent trees a call of the host speaks of ([`TreeHost::tree_let_go`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LentTree {
    Token,
    String,
}

/// What the owner of the lent trees says to its host ([`TreeHost::says`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TreeWord<'a> {
    NoRuntime,
    #[non_exhaustive]
    NoSweep {
        index: &'a [String],
        ttl_s: u32,
        sweep_s: u32,
    },
    #[non_exhaustive]
    NoSizePass {
        index: &'a [String],
        max_size: u64,
        sweep_s: u32,
    },
    PurgePanicked,
    #[non_exhaustive]
    Unheard {
        events: u64,
    },
}

/// Prompts kept per tree between takes ([`LentTrees::take_sent`]).
const SENT_KEPT: usize = 1 << 14;

/// The owner of the trees the engine is lent: for each model a token tree, a string tree, a token
/// tree for each side of its pair, and its placement map under a hash index.
#[derive(Debug)]
pub struct LentTrees<H> {
    in_force: ArcSwap<InForce>,
    stores: Mutex<Vec<SizedTrees>>,
    stores_snap: ArcSwap<Vec<Arc<TreeStoreView>>>,
    placements: Mutex<Vec<TimedPlacements>>,
    placements_snap: ArcSwap<Vec<Arc<PlacementStoreView>>>,
    keeps_sent: AtomicBool,
    /// Peer writes (`credit`, `apply_repair`) hold this across `takes` and insert; a purge passes
    /// through it before its walk (the registry drops a worker before announcing `Removed`).
    purge: Mutex<()>,
    host: Arc<H>,
}

type TreeKey = (usize, u64, u32, u32);
type PlacementKey = (u32, u32);

#[derive(Debug)]
struct InForce {
    document: PolicySpec,
    page: usize,
}

impl InForce {
    fn entry<'a>(&'a self, model: &str, default: &'a IndexSpec) -> &'a IndexSpec {
        self.document
            .index_for(model)
            .map_or(default, |(_, entry)| entry)
    }

    fn key_by(&self, entry: &IndexSpec) -> TreeKey {
        (
            self.page,
            entry.max_size,
            entry.ttl_seconds(),
            entry.sweep_s,
        )
    }

    fn tree_key(&self, model: &str) -> TreeKey {
        let default = IndexSpec::default();
        self.key_by(self.entry(model, &default))
    }

    fn tree_key_if_tree(&self, model: &str) -> Option<TreeKey> {
        let default = IndexSpec::default();
        let entry = self.entry(model, &default);
        (entry.kind == IndexKind::Tree).then(|| self.key_by(entry))
    }

    fn placement_key(&self, model: &str) -> PlacementKey {
        let default = IndexSpec::default();
        let entry = self.entry(model, &default);
        (entry.ttl_seconds(), entry.sweep_s)
    }
}

fn page_of(document: &PolicySpec) -> usize {
    let size = Gates::of(None, None, document.view.block_size).block_size;
    usize::try_from(size).unwrap_or(usize::MAX)
}

#[derive(Debug)]
struct PlacementStoreView {
    ttl_s: u32,
    sweep_s: u32,
    maps: Arc<ModelPlacements>,
}

impl PlacementStoreView {
    fn key(&self) -> PlacementKey {
        (self.ttl_s, self.sweep_s)
    }
}

#[derive(Debug)]
struct TimedPlacements {
    view: Arc<PlacementStoreView>,
    _sweep: Option<PeriodicTask>,
}

impl Deref for TimedPlacements {
    type Target = PlacementStoreView;

    fn deref(&self) -> &Self::Target {
        &self.view
    }
}

impl TimedPlacements {
    fn view(&self) -> Arc<PlacementStoreView> {
        Arc::clone(&self.view)
    }

    /// The longest cadence (the routing settings' interval of zero) starts no sweep: nothing bounds
    /// the map.
    fn new<H: TreeHost>(host: &Arc<H>, ttl_s: u32, sweep_s: u32) -> Self {
        let maps = Arc::new(ModelPlacements::new());
        let sweep = (sweep_s != u32::MAX).then(|| {
            let (host, maps) = (Arc::clone(host), Arc::clone(&maps));
            let ttl = Duration::from_secs(u64::from(ttl_s));
            PeriodicTask::spawn(u64::from(sweep_s), "PlacementSweep", move || {
                host.sweep(&maps, ttl, Instant::now());
            })
        });
        Self {
            view: Arc::new(PlacementStoreView {
                ttl_s,
                sweep_s,
                maps,
            }),
            _sweep: sweep,
        }
    }
}

#[derive(Debug, Default)]
struct SideTrees {
    prefills: OnceLock<ModelTrees>,
    decodes: OnceLock<ModelTrees>,
}

impl SideTrees {
    fn made(&self) -> impl Iterator<Item = &ModelTrees> {
        [&self.prefills, &self.decodes]
            .into_iter()
            .filter_map(OnceLock::get)
    }
}

fn each_map<'a>(own: &'a ModelTrees, sides: &'a SideTrees) -> impl Iterator<Item = &'a ModelTrees> {
    std::iter::once(own).chain(sides.made())
}

#[derive(Clone, Copy, Debug)]
enum Kept {
    Own,
    Prefills,
    Decodes,
}

#[derive(Debug)]
struct TreeStoreView {
    page: usize,
    max_size: u64,
    ttl_s: u32,
    sweep_s: u32,
    trees: Arc<ModelTrees>,
    sides: Arc<SideTrees>,
    unsaid: AtomicBool,
}

impl TreeStoreView {
    fn key(&self) -> TreeKey {
        (self.page, self.max_size, self.ttl_s, self.sweep_s)
    }

    fn maps(&self) -> (Arc<ModelTrees>, Arc<SideTrees>) {
        (Arc::clone(&self.trees), Arc::clone(&self.sides))
    }
}

#[derive(Debug)]
struct SizedTrees {
    view: Arc<TreeStoreView>,
    _size_pass: Option<PeriodicTask>,
}

impl Deref for SizedTrees {
    type Target = TreeStoreView;

    fn deref(&self) -> &Self::Target {
        &self.view
    }
}

impl SizedTrees {
    fn view(&self) -> Arc<TreeStoreView> {
        Arc::clone(&self.view)
    }

    /// The longest cadence (the routing settings' interval of zero) starts no pass: the trees are
    /// held to no size and no lifetime.
    fn new<H: TreeHost>(
        host: &Arc<H>,
        page: usize,
        max_size: u64,
        ttl_s: u32,
        sweep_s: u32,
    ) -> Self {
        let trees = Arc::new(ModelTrees::new(page));
        let sides = Arc::new(SideTrees::default());
        let size_pass = (sweep_s != u32::MAX).then(|| {
            let (host, trees, sides) = (Arc::clone(host), Arc::clone(&trees), Arc::clone(&sides));
            let max_size = usize::try_from(max_size).unwrap_or(usize::MAX);
            let ttl = Duration::from_secs(u64::from(ttl_s));
            PeriodicTask::spawn(u64::from(sweep_s), "Eviction", move || {
                for map in each_map(&trees, &sides) {
                    host.hold_to_size(map, max_size, ttl);
                }
            })
        });
        Self {
            view: Arc::new(TreeStoreView {
                page,
                max_size,
                ttl_s,
                sweep_s,
                trees,
                sides,
                unsaid: AtomicBool::new(size_pass.is_none() && max_size != u64::MAX),
            }),
            _size_pass: size_pass,
        }
    }
}

impl<H: TreeHost> LentTrees<H> {
    fn of_document(host: H, document: PolicySpec, page: u32) -> Self {
        let page = usize::try_from(page).unwrap_or(usize::MAX);
        Self {
            in_force: ArcSwap::from_pointee(InForce { document, page }),
            stores: Mutex::new(Vec::new()),
            stores_snap: ArcSwap::from_pointee(Vec::new()),
            placements: Mutex::new(Vec::new()),
            placements_snap: ArcSwap::from_pointee(Vec::new()),
            keeps_sent: AtomicBool::new(false),
            purge: Mutex::new(()),
            host: Arc::new(host),
        }
    }

    fn made<G: Generation>(doc: &PolicySpec, page: u32, workers: &WorkerRegistry<G>) -> Arc<Self>
    where
        H: Default,
    {
        let trees = Arc::new(Self::of_document(H::default(), doc.clone(), page));
        match Handle::try_current() {
            Ok(runtime) => trees.follow_removals(workers, &runtime),
            Err(_) => trees.host.says(TreeWord::NoRuntime),
        }
        trees
    }

    /// The owner in `cell`, made with a `Default` host by the first call under `document`, whose
    /// block size is `page` tokens, the size its applied form answers
    /// ([`AppliedSpec::block_size`](crate::document::AppliedSpec::block_size)); [`Self::follow`]
    /// reads the page from its own spec. Every later call is handed that owner, whatever it names.
    ///
    /// On the runtime the first call is made on, the owner starts the task that takes a worker
    /// `workers` lost out of the trees; where none is entered it starts none and tells the host
    /// ([`TreeWord::NoRuntime`]). `workers` is the worker crate's registry, whose events close
    /// with the registry alone; the maker takes no [`Members`](crate::engine::Members), whose
    /// subscription can close while its registry stands and leave no task to purge.
    ///
    /// ```
    /// use std::sync::{Arc, OnceLock};
    ///
    /// use smg_grand_central::{
    ///     document::{AppliedSpec, PolicySpec},
    ///     engine::{LentTrees, TreeHost},
    /// };
    /// use smg_worker::registry::{Generation, WorkerRegistry};
    ///
    /// fn lent<H, G>(
    ///     document: &PolicySpec,
    ///     spec: &AppliedSpec,
    ///     workers: &WorkerRegistry<G>,
    /// ) -> Arc<LentTrees<H>>
    /// where
    ///     H: TreeHost + Default,
    ///     G: Generation,
    /// {
    ///     LentTrees::lend(&OnceLock::new(), document, spec.block_size(), workers)
    /// }
    /// ```
    ///
    /// ```compile_fail,E0308
    /// use std::sync::{Arc, OnceLock};
    ///
    /// use smg_grand_central::{
    ///     document::PolicySpec,
    ///     engine::{LentTrees, Members, TreeHost},
    /// };
    ///
    /// fn lent<H>(document: &PolicySpec, workers: &dyn Members) -> Arc<LentTrees<H>>
    /// where
    ///     H: TreeHost + Default,
    /// {
    ///     LentTrees::lend(&OnceLock::new(), document, 16, workers)
    /// }
    /// ```
    pub fn lend<G: Generation>(
        cell: &OnceLock<Arc<Self>>,
        document: &PolicySpec,
        page: u32,
        workers: &WorkerRegistry<G>,
    ) -> Arc<Self>
    where
        H: Default,
    {
        Arc::clone(cell.get_or_init(|| Self::made(document, page, workers)))
    }

    /// Puts the trees of `cell` under `document`, a spec about to be put in force: `None` where no
    /// owner stood yet, else the spec the trees followed before.
    pub fn under<G: Generation>(
        cell: &OnceLock<Arc<Self>>,
        document: PolicySpec,
        reads: bool,
        page: u32,
        workers: &WorkerRegistry<G>,
    ) -> Option<PolicySpec>
    where
        H: Default,
    {
        match cell.get() {
            Some(trees) => Some(trees.follow(document)),
            None if reads => {
                let mut made = false;
                let trees = cell.get_or_init(|| {
                    made = true;
                    Self::made(&document, page, workers)
                });
                (!made).then(|| trees.follow(document))
            }
            None => None,
        }
    }

    /// A follow lets nothing go (a retirement does), so a follow back behind a refused apply finds
    /// each tree with its prompts.
    pub fn follow(&self, document: PolicySpec) -> PolicySpec {
        let page = page_of(&document);
        let prev = self.in_force.swap(Arc::new(InForce { document, page }));
        Arc::try_unwrap(prev).map_or_else(|shared| shared.document.clone(), |owned| owned.document)
    }

    /// Lets go of every store of trees or maps whose page, size, lifetime or cadence the spec in
    /// force states no more.
    pub fn retire(&self) {
        let (page, (sized, timed)): (usize, (Vec<_>, Vec<_>)) = {
            let in_force = self.in_force.load();
            let defaults = IndexSpec::default();
            let entries = in_force.document.index.values().chain([&defaults]);
            let numbers = entries
                .map(|entry| {
                    let (max_size, ttl_s, sweep_s) =
                        (entry.max_size, entry.ttl_seconds(), entry.sweep_s);
                    ((max_size, ttl_s, sweep_s), (ttl_s, sweep_s))
                })
                .unzip();
            (in_force.page, numbers)
        };
        // Each store is taken out under its lock and dropped behind it: the drop waits for the
        // timer's thread.
        let (kept, left) = {
            let mut stores = self.stores.lock();
            let (kept, left): (Vec<_>, Vec<_>) =
                std::mem::take(&mut *stores).into_iter().partition(|store| {
                    store.page == page
                        && sized.contains(&(store.max_size, store.ttl_s, store.sweep_s))
                });
            let views: Vec<_> = kept.iter().map(SizedTrees::view).collect();
            let lent: Vec<_> = kept
                .iter()
                .map(|store| ((store.max_size, store.ttl_s, store.sweep_s), store.maps()))
                .collect();
            *stores = kept;
            self.stores_snap.store(Arc::new(views));
            (lent, left)
        };
        // The gauges are set to nothing behind the drop, where no pass of the store writes them
        // again.
        let gone: Vec<_> = left.iter().map(|store| store.maps()).collect();
        drop(left);
        for (trees, sides) in &gone {
            for map in each_map(trees, sides) {
                map.evict_token_trees(usize::MAX, |model, _| {
                    self.host.tree_let_go(model, LentTree::Token);
                });
                map.evict_string_trees(usize::MAX, |model, _| {
                    self.host.tree_let_go(model, LentTree::String);
                });
            }
        }
        for (numbers, (trees, sides)) in &kept {
            let mut models = BTreeSet::new();
            for map in each_map(trees, sides) {
                map.evict_token_trees(usize::MAX, |model, _| {
                    models.insert(model.to_owned());
                });
                map.evict_string_trees(usize::MAX, |model, _| {
                    models.insert(model.to_owned());
                });
            }
            let stays = |entry: &IndexSpec| {
                (entry.max_size, entry.ttl_seconds(), entry.sweep_s) == *numbers
            };
            for model in models.iter().filter(|model| !self.takes(model, stays)) {
                for map in each_map(trees, sides) {
                    if let Some(tree) = map.token_tree(model) {
                        tree.evict_tenant_by_size(0);
                    }
                    if let Some(tree) = map.string_tree(model) {
                        tree.evict_tenant_by_size(0);
                    }
                }
            }
        }
        let (kept, left) = {
            let mut stores = self.placements.lock();
            let (kept, left): (Vec<_>, Vec<_>) = std::mem::take(&mut *stores)
                .into_iter()
                .partition(|store| timed.contains(&(store.ttl_s, store.sweep_s)));
            let views: Vec<_> = kept.iter().map(TimedPlacements::view).collect();
            let lent: Vec<_> = kept
                .iter()
                .map(|store| ((store.ttl_s, store.sweep_s), Arc::clone(&store.maps)))
                .collect();
            *stores = kept;
            self.placements_snap.store(Arc::new(views));
            (lent, left)
        };
        // The maps' gauges the same way: a sweep at the longest lifetime drops no holder.
        let gone: Vec<_> = left.iter().map(|store| Arc::clone(&store.maps)).collect();
        drop(left);
        for maps in gone {
            maps.sweep(Duration::MAX, Instant::now(), |model, _| {
                self.host.map_let_go(model);
            });
        }
        for (numbers, maps) in kept {
            let mut models = Vec::new();
            maps.sweep(Duration::MAX, Instant::now(), |model, _| {
                models.push(model.to_owned());
            });
            let stays = |entry: &IndexSpec| (entry.ttl_seconds(), entry.sweep_s) == numbers;
            for model in models.iter().filter(|model| !self.takes(model, stays)) {
                if let Some(map) = maps.get(model) {
                    map.clear();
                }
            }
        }
    }

    /// Keeps the prompts requests send in every lent string tree, for [`Self::take_sent`].
    pub fn keep_sent(&self) {
        // Raised ahead of the copy: a tree made beside this call reads it, or is in the copy.
        self.keeps_sent.store(true, Ordering::Release);
        let stores: Vec<_> = self
            .stores
            .lock()
            .iter()
            .map(|s| Arc::clone(&s.trees))
            .collect();
        for trees in &stores {
            for (_, tree) in trees.string_trees_by_model() {
                tree.keep_ends(SENT_KEPT);
            }
        }
    }

    /// Hands `each` each sent prompt since the last call, hashed on this thread, and returns
    /// how many full end logs left out. Every log is taken before the first `each`, so `each`
    /// may follow, retire or send, and a prompt it sends goes out at the next call.
    pub fn take_sent(&self, mut each: impl FnMut(&str, u64, &TenantId)) -> u64 {
        let unnamed = self.host.unnamed_key();
        let stores: Vec<_> = loop {
            let in_force = self.in_force.load();
            let snap = self.stores_snap.load();
            if Arc::ptr_eq(&in_force, &self.in_force.load()) {
                // In a store the empty id sizes and the unnamed key does not, the unnamed key's tree
                // was lent to `""`: it goes out as `""`, which `dated_text_tree` takes back there.
                let star = in_force
                    .tree_key_if_tree("")
                    .filter(|n| in_force.tree_key_if_tree(unnamed).as_ref() != Some(n));
                break snap
                    .iter()
                    .map(|s| (star == Some(s.key()), Arc::clone(&s.trees)))
                    .collect();
            }
            std::hint::spin_loop();
        };
        let (mut out, mut drained) = (0, Vec::new());
        for (as_empty, trees) in stores {
            for (model, tree) in trees.string_trees_by_model() {
                let key = if as_empty && model == unnamed {
                    String::new()
                } else {
                    model
                };
                let mut ends = Vec::new();
                out += tree.take_ends(|h, w| ends.push((h, Arc::clone(w))));
                if !ends.is_empty() {
                    drained.push((key, ends));
                }
            }
        }
        for (key, ends) in drained {
            for (h, w) in ends {
                each(&key, h, &w);
            }
        }
        out
    }

    /// Credits `w` on `m`'s string tree if `hash` is known; no store if declined.
    pub fn credit(&self, (m, hash): (&str, u64), w: &str, takes: impl FnOnce() -> bool) -> bool {
        let _guard = self.purge.lock();
        !takes()
            || self
                .text_store(m)
                .is_none_or(|(_, _, t)| t.insert_tenant_by_hash(hash, w))
    }

    /// Applies peer repair entries for `model`, returning entries with at least one holder.
    pub fn apply_repair<'t>(
        &self,
        model: &str,
        entries: impl IntoIterator<Item = (&'t str, impl IntoIterator<Item = (&'t str, Option<u32>)>)>,
        mut takes: impl FnMut(&str) -> bool,
    ) -> usize {
        let (mut applied, mut cached) = (0, None::<(Arc<ModelTrees>, StampClock)>);
        for (text, holders) in entries.into_iter().filter(|(t, _)| !t.is_empty()) {
            let (hash, _guard, now) = (hash_node_path(text), self.purge.lock(), Instant::now());
            let (mut slot, mut hit) = (None, false);
            for (w, age) in holders.into_iter().filter(|(w, _)| takes(w)) {
                let Some((u, m, t)) = slot.get_or_insert_with(|| self.text_store(model)) else {
                    break;
                };
                let stamp = age.and_then(|s| {
                    let c = match &mut cached {
                        Some((same, c)) if Arc::ptr_eq(same, m) => c,
                        c => &c.insert((Arc::clone(m), m.stamp_clock())).1,
                    };
                    (!(*u && c.started_before(s, now))).then(|| c.stamp(StampKind::String, s, now))
                });
                t.insert_text_with_hash_unless_named(text, w, hash, stamp);
                hit = true;
            }
            applied += usize::from(hit);
        }
        applied
    }

    /// The lent string tree of `model` and its clock, or `None` when its index is not a tree.
    pub fn dated_text_tree(&self, model: &str) -> Option<(StampClock, Arc<StringTree>)> {
        self.text_store(model).map(|(_, m, t)| (m.stamp_clock(), t))
    }

    fn warm_hit<V, K: PartialEq, R>(
        &self,
        in_force: &Arc<InForce>,
        snap: &ArcSwap<Vec<Arc<V>>>,
        key: K,
        view_key: impl Fn(&V) -> K,
        f: impl FnOnce(&Arc<V>) -> R,
    ) -> Option<R> {
        let guard = snap.load();
        let view = guard.iter().find(|v| view_key(v) == key)?;
        Arc::ptr_eq(in_force, &self.in_force.load()).then(|| f(view))
    }

    fn text_store(&self, model: &str) -> Option<(bool, Arc<ModelTrees>, Arc<StringTree>)> {
        let store = {
            let f = self.in_force.load();
            let key = f.tree_key_if_tree(model)?;
            self.warm_hit(&f, &self.stores_snap, key, TreeStoreView::key, Arc::clone)
        };
        let store = match store {
            Some(store) => store,
            None => self.tree_store_or_insert(model)?,
        };
        let undated = store.sweep_s == u32::MAX || store.ttl_s == u32::MAX;
        let tree = self.lent_string_tree(&store.trees, model);
        Some((undated, Arc::clone(&store.trees), tree))
    }

    fn takes(&self, key: &str, stays: impl Fn(&IndexSpec) -> bool) -> bool {
        let unnamed = (key == self.host.unnamed_key()).then_some("");
        let in_force = self.in_force.load();
        let defaults = IndexSpec::default();
        [Some(key), unnamed]
            .into_iter()
            .flatten()
            .any(|model| stays(in_force.entry(model, &defaults)))
    }

    fn key_of<'a>(&'a self, model: &'a str) -> &'a str {
        if model.is_empty() {
            self.host.unnamed_key()
        } else {
            model
        }
    }

    /// Whether the token tree page of the spec the trees follow is `block_size` tokens.
    pub fn pages_by(&self, block_size: u32) -> bool {
        usize::try_from(block_size).is_ok_and(|size| size == self.in_force.load().page)
    }

    /// The number of the spec the trees are sized by.
    #[cfg(any(test, feature = "test-util"))]
    pub fn follows(&self) -> u64 {
        self.in_force.load().document.generation
    }

    /// Holds the lock of the stores of trees until dropped; a retirement waits on it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn hold_stores(&self) -> impl Drop + '_ {
        self.stores.lock()
    }

    /// How many maps of trees the stores made for a pair's sides.
    #[cfg(any(test, feature = "test-util"))]
    pub fn side_maps(&self) -> usize {
        self.stores_snap
            .load()
            .iter()
            .map(|store| store.sides.made().count())
            .sum()
    }

    /// The token tree of `model`, as the engine is lent it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn token_tree(&self, model: &str) -> Arc<TokenTree> {
        self.token_tree_of(model, Kept::Own)
    }

    /// The string tree of `model`, as the engine is lent it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn string_tree(&self, model: &str) -> Arc<StringTree> {
        self.string_tree_of(model)
    }

    /// The placement map of `model`, as the engine is lent it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn placement_map(&self, model: &str) -> Arc<PlacementMap> {
        self.placement_map_of(model)
    }

    /// Re-reads `in_force` under `self.placements` so a slow-path creation stands whole on one
    /// side of any concurrent `retire()` and never remakes a retired store.
    #[cold]
    #[inline(never)]
    fn placement_or_insert(&self, model: &str) -> (Arc<ModelPlacements>, Option<PlacementKey>) {
        let mut stores = self.placements.lock();
        let key = self.in_force.load().placement_key(model);
        if let Some(store) = stores.iter().find(|store| store.key() == key) {
            return (Arc::clone(&store.maps), None);
        }
        let store = TimedPlacements::new(&self.host, key.0, key.1);
        let unswept = store._sweep.is_none().then_some(key);
        let maps = Arc::clone(&store.maps);
        stores.push(store);
        let views: Vec<_> = stores.iter().map(TimedPlacements::view).collect();
        self.placements_snap.store(Arc::new(views));
        (maps, unswept)
    }

    fn placement_map_of(&self, model: &str) -> Arc<PlacementMap> {
        let hit = {
            let f = self.in_force.load();
            self.warm_hit(
                &f,
                &self.placements_snap,
                f.placement_key(model),
                PlacementStoreView::key,
                |v| v.maps.get_or_new(self.key_of(model)),
            )
        };
        if let Some(map) = hit {
            return map;
        }
        let (maps, unswept) = self.placement_or_insert(model);
        // No store lock is held across `get_or_new` or the host's word.
        let map = maps.get_or_new(self.key_of(model));
        if let Some((ttl_s, sweep_s)) = unswept {
            let index: Vec<String> = self
                .in_force
                .load()
                .document
                .index
                .iter()
                .filter(|(_, entry)| {
                    entry.kind == IndexKind::Hash
                        && entry.ttl_seconds() == ttl_s
                        && entry.sweep_s == sweep_s
                })
                .map(|(key, _)| key.clone())
                .collect();
            self.host.says(TreeWord::NoSweep {
                index: &index,
                ttl_s,
                sweep_s,
            });
        }
        map
    }

    fn token_tree_from(
        &self,
        store: &TreeStoreView,
        model: &str,
        kept: Kept,
    ) -> (Arc<TokenTree>, Option<TreeKey>) {
        let unheld = if store.unsaid.load(Ordering::Relaxed) {
            store.unsaid.swap(false, Ordering::AcqRel)
        } else {
            false
        };
        let side = match kept {
            Kept::Own => None,
            Kept::Prefills => Some(&store.sides.prefills),
            Kept::Decodes => Some(&store.sides.decodes),
        };
        // The side's map takes the store's own page: the page in force can have moved since the
        // store was found.
        let map = side.map_or(&*store.trees, |side| {
            side.get_or_init(|| ModelTrees::new(store.page))
        });
        let tree = map.token_tree_or_new(self.key_of(model));
        (tree, unheld.then(|| store.key()))
    }

    fn token_tree_of(&self, model: &str, kept: Kept) -> Arc<TokenTree> {
        let hit = {
            let f = self.in_force.load();
            self.warm_hit(
                &f,
                &self.stores_snap,
                f.tree_key(model),
                TreeStoreView::key,
                |s| self.token_tree_from(s, model, kept),
            )
        };
        let (tree, unheld) = match hit {
            Some(hit) => hit,
            None => self.token_tree_from(&self.store_or_insert(model), model, kept),
        };
        if let Some((_, max_size, _, sweep_s)) = unheld {
            let index: Vec<String> = self
                .in_force
                .load()
                .document
                .index
                .iter()
                .filter(|(_, entry)| {
                    entry.kind == IndexKind::Tree
                        && entry.max_size == max_size
                        && entry.sweep_s == sweep_s
                })
                .map(|(key, _)| key.clone())
                .collect();
            self.host.says(TreeWord::NoSizePass {
                index: &index,
                max_size,
                sweep_s,
            });
        }
        tree
    }

    fn string_tree_of(&self, model: &str) -> Arc<StringTree> {
        let hit = {
            let f = self.in_force.load();
            self.warm_hit(
                &f,
                &self.stores_snap,
                f.tree_key(model),
                TreeStoreView::key,
                |s| self.lent_string_tree(&s.trees, model),
            )
        };
        hit.unwrap_or_else(|| self.lent_string_tree(&self.store_or_insert(model).trees, model))
    }

    fn lent_string_tree(&self, trees: &ModelTrees, model: &str) -> Arc<StringTree> {
        let tree = trees.string_tree_or_new(self.key_of(model));
        if self.keeps_sent.load(Ordering::Acquire) {
            tree.keep_ends(SENT_KEPT);
        }
        tree
    }

    /// Re-reads `in_force` under `self.stores` so a slow-path creation stands whole on one side of
    /// any concurrent `retire()` and never remakes a retired store.
    #[cold]
    #[inline(never)]
    fn store_or_insert(&self, model: &str) -> Arc<TreeStoreView> {
        let mut stores = self.stores.lock();
        let key = self.in_force.load().tree_key(model);
        self.store_at(&mut stores, key)
    }

    #[cold]
    #[inline(never)]
    fn tree_store_or_insert(&self, model: &str) -> Option<Arc<TreeStoreView>> {
        let mut stores = self.stores.lock();
        let key = self.in_force.load().tree_key_if_tree(model)?;
        Some(self.store_at(&mut stores, key))
    }

    fn store_at(&self, stores: &mut Vec<SizedTrees>, key: TreeKey) -> Arc<TreeStoreView> {
        if let Some(store) = stores.iter().find(|store| store.key() == key) {
            return store.view();
        }
        let store = SizedTrees::new(&self.host, key.0, key.1, key.2, key.3);
        let view = store.view();
        stores.push(store);
        let views: Vec<_> = stores.iter().map(SizedTrees::view).collect();
        self.stores_snap.store(Arc::new(views));
        view
    }

    fn follow_removals<G: Generation>(
        self: &Arc<Self>,
        registry: &WorkerRegistry<G>,
        runtime: &Handle,
    ) {
        let mut events = registry.subscribe_events();
        let trees = Arc::downgrade(self);
        runtime.spawn(async move {
            loop {
                let mut left = Left::default();
                match events.recv().await {
                    Ok(event) => left.note(&event),
                    Err(RecvError::Lagged(lost)) => left.missed(lost),
                    Err(RecvError::Closed) => return,
                }
                loop {
                    match events.try_recv() {
                        Ok(event) => left.note(&event),
                        Err(TryRecvError::Lagged(lost)) => left.missed(lost),
                        Err(TryRecvError::Empty | TryRecvError::Closed) => break,
                    }
                }
                let Some(trees) = trees.upgrade() else {
                    return;
                };
                if !left.asks_for_a_purge() {
                    continue;
                }
                let host = Arc::clone(&trees.host);
                let purge = tokio::task::spawn_blocking(move || trees.forget_the_removed(&left));
                if let Err(ended) = purge.await {
                    if ended.is_panic() {
                        host.says(TreeWord::PurgePanicked);
                    }
                    return;
                }
            }
        });
    }

    /// Removes each address in `addresses` from every lent token tree, string tree and placement
    /// map.
    pub fn forget_workers<S: AsRef<str>>(&self, addresses: &[S]) {
        if addresses.is_empty() {
            return;
        }
        let left = Left {
            addresses: addresses.iter().map(|a| a.as_ref().to_owned()).collect(),
            unheard: 0,
        };
        self.forget_the_removed(&left);
    }

    /// A worker is taken out even where one stands at the address again: its cache may not have
    /// outlived the one that left.
    fn forget_the_removed(&self, left: &Left) {
        if let Some(events) = left.unheard() {
            self.host.says(TreeWord::Unheard { events });
        }
        // Barrier: drain in-flight peer writes without holding the lock across the walk.
        drop(self.purge.lock());
        // Clone the outer snapshot `Arc` and drop the `ArcSwap` guard before slow tree purges.
        let stores = self.stores_snap.load_full();
        let maps = || {
            stores
                .iter()
                .flat_map(|store| each_map(&store.trees, &store.sides))
        };
        for tree in maps().flat_map(ModelTrees::token_trees) {
            left.purge(
                || tree.evict_tenant_by_size(0),
                |worker| tree.remove_tenant_all(worker),
            );
        }
        for tree in maps().flat_map(ModelTrees::string_trees) {
            left.purge(
                || tree.evict_tenant_by_size(0),
                |worker| tree.remove_tenant_all(worker),
            );
        }
        let placements = self.placements_snap.load_full();
        for store in placements.iter() {
            if left.unheard > 0 {
                self.host.sweep(&store.maps, Duration::ZERO, Instant::now());
            }
            store.maps.remove_workers(&left.addresses);
        }
    }
}

#[derive(Debug, Default)]
struct Left {
    addresses: Vec<String>,
    unheard: u64,
}

impl Left {
    /// A worker replaced at its address keeps what the trees and maps hold for it, for a model it
    /// no longer serves too.
    fn note(&mut self, event: &WorkerEvent) {
        if let WorkerEvent::Removed { worker, .. } = event {
            self.addresses.push(worker.url().to_owned());
        }
    }

    fn missed(&mut self, events: u64) {
        self.unheard += events;
    }

    fn unheard(&self) -> Option<u64> {
        (self.unheard > 0).then_some(self.unheard)
    }

    fn asks_for_a_purge(&self) -> bool {
        self.unheard > 0 || !self.addresses.is_empty()
    }

    fn purge(&self, empty: impl FnOnce(), forget: impl Fn(&TenantId)) {
        if self.unheard > 0 {
            // This call may run beside the size pass's own: the second of the two to take a worker
            // out of a node debits nothing.
            empty();
        }
        for address in &self.addresses {
            forget(&TenantId::from(address.as_str()));
        }
    }
}

/// One object answering the engine about its workers' caches: the host's cache-event indexes and
/// the trees it lends.
pub struct EngineCaches<E, H> {
    events: Option<Arc<E>>,
    trees: Arc<OnceLock<Arc<LentTrees<H>>>>,
}

impl<E, H> EngineCaches<E, H> {
    /// The one object over `events` and the cell `trees`, or `None` where there are no indexes, no
    /// trees and no `later` spec that can fill the cell.
    pub fn of(
        events: Option<Arc<E>>,
        trees: Arc<OnceLock<Arc<LentTrees<H>>>>,
        later: bool,
    ) -> Option<Self> {
        (events.is_some() || trees.get().is_some() || later).then_some(Self { events, trees })
    }
}

impl<E: CacheIndexes, H: TreeHost> CacheIndexes for EngineCaches<E, H> {
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>> {
        CacheIndexes::index(self.events.as_deref()?, model)
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        CacheIndexes::block_size(self.events.as_deref()?, model)
    }

    /// The tree of the prompts sent to the workers that serve the model at
    /// the phase: for a single request the model's tree, for each side of a
    /// pair a tree of the side's own. No side reads the single requests' tree
    /// or the other side's, and the encode phase is lent none.
    fn token_tree(&self, model: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        let kept = match phase {
            Phase::Single => Kept::Own,
            Phase::Prefill => Kept::Prefills,
            Phase::Decode => Kept::Decodes,
            Phase::Encode => return None,
        };
        Some(self.trees.get()?.token_tree_of(model, kept))
    }

    fn string_tree(&self, model: &str, phase: Phase) -> Option<Arc<StringTree>> {
        match phase {
            Phase::Single => Some(self.trees.get()?.string_tree_of(model)),
            Phase::Prefill | Phase::Decode | Phase::Encode => None,
        }
    }

    fn placement_map(&self, model: &str, phase: Phase) -> Option<Arc<PlacementMap>> {
        match phase {
            Phase::Single => Some(self.trees.get()?.placement_map_of(model)),
            Phase::Prefill | Phase::Decode | Phase::Encode => None,
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/lent_trees/tests.rs"]
pub(super) mod tests;

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/lent_trees/concurrency.rs"]
mod concurrency;
