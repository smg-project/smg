use std::{
    collections::{BTreeSet, VecDeque},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use kv_index::{
    hash_node_path, ModelPlacements, ModelTrees, PlacementMap, StampClock, TenantId, TokenTree,
    Tree as StringTree,
};
use parking_lot::{MappedMutexGuard, Mutex, MutexGuard};
use rustc_hash::FxHashMap;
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

/// A pass runs on its store's timer thread and the key is asked under the owner's lock of its
/// stores, so the host calls nothing of the owner from an answer.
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

/// Prompts kept per tree between takes ([`LentTrees::take_sent`]) and waiting peer sends.
const SENT_KEPT: usize = 1 << 14;

/// The size, in a string tree's own unit, of the texts kept of peers' answers.
const HEARD_KEPT: usize = 1 << 25;

/// The sends of peers that wait for their text: by its path hash, its turn and each send.
#[derive(Debug, Default)]
struct Awaited {
    sends: FxHashMap<u64, (u64, Vec<(String, TenantId)>)>,
    /// Each waiting hash with its turn, oldest first, to make room for a new one.
    order: VecDeque<(u64, u64)>,
    next: u64,
    dropped: u64,
}

/// The owner of the trees the engine is lent: for each model a token tree, a string tree, a token
/// tree for each side of its pair, and its placement map under a hash index.
#[derive(Debug)]
pub struct LentTrees<H> {
    in_force: Mutex<InForce>,
    stores: Mutex<Vec<SizedTrees>>,
    placements: Mutex<Vec<TimedPlacements>>,
    keeps_sent: AtomicBool,
    awaited: Mutex<Awaited>,
    /// The texts of peers' answers, for no worker: no decision reads it.
    heard: StringTree,
    host: Arc<H>,
}

#[derive(Debug)]
struct InForce {
    document: PolicySpec,
    page: usize,
}

fn page_of(document: &PolicySpec) -> usize {
    let size = Gates::of(None, None, document.view.block_size).block_size;
    usize::try_from(size).unwrap_or(usize::MAX)
}

#[derive(Debug)]
struct TimedPlacements {
    ttl_s: u32,
    sweep_s: u32,
    maps: Arc<ModelPlacements>,
    _sweep: Option<PeriodicTask>,
}

impl TimedPlacements {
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
            ttl_s,
            sweep_s,
            maps,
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
struct SizedTrees {
    page: usize,
    max_size: u64,
    ttl_s: u32,
    sweep_s: u32,
    trees: Arc<ModelTrees>,
    sides: Arc<SideTrees>,
    unsaid: bool,
    _size_pass: Option<PeriodicTask>,
}

impl SizedTrees {
    fn maps(&self) -> (Arc<ModelTrees>, Arc<SideTrees>) {
        (Arc::clone(&self.trees), Arc::clone(&self.sides))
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
            page,
            max_size,
            ttl_s,
            sweep_s,
            trees,
            sides,
            unsaid: size_pass.is_none() && max_size != u64::MAX,
            _size_pass: size_pass,
        }
    }
}

impl<H: TreeHost> LentTrees<H> {
    fn of_document(host: H, document: PolicySpec, page: u32) -> Self {
        let page = usize::try_from(page).unwrap_or(usize::MAX);
        Self {
            in_force: Mutex::new(InForce { document, page }),
            stores: Mutex::new(Vec::new()),
            placements: Mutex::new(Vec::new()),
            keeps_sent: AtomicBool::new(false),
            awaited: Mutex::default(),
            heard: StringTree::new(),
            host: Arc::new(host),
        }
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
        let made = || {
            let trees = Arc::new(Self::of_document(H::default(), document.clone(), page));
            match Handle::try_current() {
                Ok(runtime) => trees.follow_removals(workers, &runtime),
                Err(_) => trees.host.says(TreeWord::NoRuntime),
            }
            trees
        };
        Arc::clone(cell.get_or_init(made))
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
            None => {
                if reads {
                    Self::lend(cell, &document, page, workers);
                }
                None
            }
        }
    }

    /// A follow lets nothing go (a retirement does), so a follow back behind a refused apply finds
    /// each tree with its prompts.
    pub fn follow(&self, document: PolicySpec) -> PolicySpec {
        let page = page_of(&document);
        std::mem::replace(&mut *self.in_force.lock(), InForce { document, page }).document
    }

    /// Lets go of every store of trees or maps whose page, size, lifetime or cadence the spec in
    /// force states no more.
    pub fn retire(&self) {
        let (page, (sized, timed)): (usize, (Vec<_>, Vec<_>)) = {
            let in_force = self.in_force.lock();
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
            let lent: Vec<_> = kept
                .iter()
                .map(|store| ((store.max_size, store.ttl_s, store.sweep_s), store.maps()))
                .collect();
            *stores = kept;
            (lent, left)
        };
        // The gauges are set to nothing behind the drop, where no pass of the store writes them
        // again.
        let gone: Vec<_> = left.iter().map(SizedTrees::maps).collect();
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
            let lent: Vec<_> = kept
                .iter()
                .map(|store| ((store.ttl_s, store.sweep_s), Arc::clone(&store.maps)))
                .collect();
            *stores = kept;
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
        for (_, tree) in self.string_trees() {
            tree.keep_ends(SENT_KEPT);
        }
    }

    /// Hands `each` each sent prompt since the last call, hashed on this thread, and returns
    /// how many full logs or waiting lists left out.
    pub fn take_sent(&self, mut each: impl FnMut(&str, u64, &TenantId)) -> u64 {
        let trees = self.string_trees().into_iter();
        let take = |(model, tree): (String, Arc<StringTree>)| {
            tree.take_ends(|path_hash, worker| each(&model, path_hash, worker))
        };
        trees.map(take).sum::<u64>() + std::mem::take(&mut self.awaited.lock().dropped)
    }

    fn string_trees(&self) -> Vec<(String, Arc<StringTree>)> {
        let stores: Vec<_> = self.stores.lock().iter().map(SizedTrees::maps).collect();
        let trees = stores
            .iter()
            .map(|(trees, _)| trees.string_trees_by_model());
        trees.flatten().collect()
    }

    /// Names `worker` as the one a peer just sent `model`'s prompt of `path_hash`, if it `takes`
    /// it. `false` where the text is not here: the worker then waits for [`Self::texts_came`].
    pub fn credit(
        &self,
        (model, path_hash): (&str, u64),
        worker: &str,
        takes: impl FnOnce() -> bool,
    ) -> bool {
        // Held over the write: the purge of a worker that leaves meanwhile comes behind it.
        let mut awaited = self.awaited.lock();
        let Some(tree) = takes().then(|| self.text_tree(model)).flatten() else {
            return true;
        };
        if tree.insert_tenant_by_hash(path_hash, worker) {
            return true;
        }
        if let Some((text, _)) = self.heard.entry_by_hash(path_hash) {
            tree.insert_text_with_hash_unless_named(&text, worker, path_hash, None);
            return true;
        }
        let Awaited {
            sends,
            order,
            next,
            dropped,
        } = &mut *awaited;
        let list = if sends.contains_key(&path_hash) {
            &mut sends.entry(path_hash).or_default().1
        } else {
            while sends.len() >= SENT_KEPT {
                let Some((oldest, at)) = order.pop_front() else {
                    break;
                };
                if sends.get(&oldest).is_some_and(|(t, _)| *t == at) {
                    sends.remove(&oldest);
                    *dropped += 1;
                }
            }
            if order.len() >= SENT_KEPT * 2 {
                order.retain(|(hash, at)| sends.get(hash).is_some_and(|(t, _)| *t == *at));
            }
            let at = *next;
            *next = at.wrapping_add(1);
            order.push_back((path_hash, at));
            &mut sends.entry(path_hash).or_insert((at, Vec::new())).1
        };
        let send = (model.to_owned(), TenantId::from(worker));
        list.retain(|earlier| *earlier != send);
        list.push(send);
        false
    }

    /// Keeps the `texts` of a peer's answer for sends to come, and names the workers that wait for
    /// one and still take it, no other: the rest of the answer is older. Returns how many it named.
    pub fn texts_came<'t>(
        &self,
        texts: impl Iterator<Item = &'t str>,
        takes: impl Fn(&str, &str) -> bool,
    ) -> usize {
        let mut named = 0;
        for text in texts {
            if text.is_empty() {
                continue;
            }
            let path_hash = hash_node_path(text);
            self.heard
                .insert_text_with_hash_unless_named(text, "a peer", path_hash, None);
            let mut awaited = self.awaited.lock();
            let sends = awaited.sends.remove(&path_hash).map(|(_, sends)| sends);
            for (model, worker) in sends.iter().flatten() {
                let tree = takes(model, worker).then(|| self.text_tree(model));
                if let Some(tree) = tree.flatten() {
                    tree.insert_text_with_hash_unless_named(text, worker, path_hash, None);
                    named += 1;
                }
            }
        }
        self.heard.evict_tenant_by_size(HEARD_KEPT);
        named
    }

    /// The lent string tree of `model`, or `None` when its index is not a tree.
    pub fn text_tree(&self, model: &str) -> Option<Arc<StringTree>> {
        let trees = self.text_trees(model)?;
        Some(self.lent_string_tree(&trees, model))
    }

    /// [`Self::text_tree`], and the clock that dates its accesses.
    pub fn dated_text_tree(&self, model: &str) -> Option<(StampClock, Arc<StringTree>)> {
        let trees = self.text_trees(model)?;
        Some((trees.stamp_clock(), self.lent_string_tree(&trees, model)))
    }

    fn text_trees(&self, model: &str) -> Option<Arc<ModelTrees>> {
        let mut stores = self.stores.lock();
        let (page, entry) = self.sized_by(model);
        if entry.kind != IndexKind::Tree {
            return None;
        }
        let at = self.store_at(&mut stores, page, &entry);
        Some(Arc::clone(&stores[at].trees))
    }

    fn takes(&self, key: &str, stays: impl Fn(&IndexSpec) -> bool) -> bool {
        let unnamed = (key == self.host.unnamed_key()).then_some("");
        let mut names = [Some(key), unnamed].into_iter().flatten();
        names.any(|model| stays(&self.entry_of(model)))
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
        usize::try_from(block_size).is_ok_and(|size| size == self.in_force.lock().page)
    }

    /// The number of the spec the trees are sized by.
    #[cfg(any(test, feature = "test-util"))]
    pub fn follows(&self) -> u64 {
        self.in_force.lock().document.generation
    }

    /// Holds the lock of the stores of trees until dropped; a retirement waits on it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn hold_stores(&self) -> impl Drop + '_ {
        self.stores.lock()
    }

    /// How many maps of trees the stores made for a pair's sides.
    #[cfg(any(test, feature = "test-util"))]
    pub fn side_maps(&self) -> usize {
        let stores = self.stores.lock();
        stores.iter().map(|store| store.sides.made().count()).sum()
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

    /// The stores' lock is the outer of the two: nothing takes a store's lock under the document's.
    fn entry_of(&self, model: &str) -> IndexSpec {
        self.sized_by(model).1
    }

    fn sized_by(&self, model: &str) -> (usize, IndexSpec) {
        let in_force = self.in_force.lock();
        let entry = in_force.document.index_for(model);
        let entry = entry.map_or_else(IndexSpec::default, |(_, entry)| entry.clone());
        (in_force.page, entry)
    }

    fn placement_map_of(&self, model: &str) -> Arc<PlacementMap> {
        let mut stores = self.placements.lock();
        let entry = self.entry_of(model);
        let (ttl_s, sweep_s) = (entry.ttl_seconds(), entry.sweep_s);
        let found = stores
            .iter()
            .position(|store| store.ttl_s == ttl_s && store.sweep_s == sweep_s);
        let at = found.unwrap_or_else(|| {
            stores.push(TimedPlacements::new(&self.host, ttl_s, sweep_s));
            stores.len() - 1
        });
        let map = stores[at].maps.get_or_new(self.key_of(model));
        let unswept = found.is_none() && stores[at]._sweep.is_none();
        // The word is said with the lock let go, and its names are read
        // behind the drop of the stores: no ask waits for the host's line.
        drop(stores);
        if unswept {
            let index: Vec<String> = self
                .in_force
                .lock()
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

    fn token_tree_of(&self, model: &str, kept: Kept) -> Arc<TokenTree> {
        let mut store = self.store_of(model);
        let (page, max_size, sweep_s) = (store.page, store.max_size, store.sweep_s);
        let unheld = std::mem::take(&mut store.unsaid);
        let (trees, sides) = store.maps();
        // The lock is let go before the lookup and the host's word: a decision that builds a
        // model's table waits on it for its tree.
        drop(store);
        let side = match kept {
            Kept::Own => None,
            Kept::Prefills => Some(&sides.prefills),
            Kept::Decodes => Some(&sides.decodes),
        };
        // The side's map takes the store's own page: the page in force can have moved since the
        // store was found.
        let map = side.map_or(&*trees, |side| side.get_or_init(|| ModelTrees::new(page)));
        let tree = map.token_tree_or_new(self.key_of(model));
        if unheld {
            let index: Vec<String> = self
                .in_force
                .lock()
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
        let trees = Arc::clone(&self.store_of(model).trees);
        self.lent_string_tree(&trees, model)
    }

    fn lent_string_tree(&self, trees: &ModelTrees, model: &str) -> Arc<StringTree> {
        let tree = trees.string_tree_or_new(self.key_of(model));
        if self.keeps_sent.load(Ordering::Acquire) {
            tree.keep_ends(SENT_KEPT);
        }
        tree
    }

    /// The entry and page are read under the stores' lock so an ask stands whole on one side of a
    /// retirement; read ahead of it, they could remake a store it just let go.
    fn store_of(&self, model: &str) -> MappedMutexGuard<'_, SizedTrees> {
        let mut stores = self.stores.lock();
        let (page, entry) = self.sized_by(model);
        let at = self.store_at(&mut stores, page, &entry);
        MutexGuard::map(stores, |stores| &mut stores[at])
    }

    fn store_at(&self, stores: &mut Vec<SizedTrees>, page: usize, entry: &IndexSpec) -> usize {
        let numbers = (page, entry.max_size, entry.ttl_seconds(), entry.sweep_s);
        let found = stores
            .iter()
            .position(|store| (store.page, store.max_size, store.ttl_s, store.sweep_s) == numbers);
        found.unwrap_or_else(|| {
            stores.push(SizedTrees::new(
                &self.host,
                page,
                entry.max_size,
                entry.ttl_seconds(),
                entry.sweep_s,
            ));
            stores.len() - 1
        })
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
        let stays = |send: &(String, TenantId)| {
            left.unheard == 0 && !left.addresses.iter().any(|address| **address == *send.1)
        };
        // A credit under way ends first, and the purge below finds it.
        self.awaited.lock().sends.retain(|_, (_, sends)| {
            sends.retain(stays);
            !sends.is_empty()
        });
        // The stores are copied out and the lock let go first: a purge walks a
        // tree up to three times a worker, and a table's build asks under this lock.
        let stores: Vec<_> = self.stores.lock().iter().map(SizedTrees::maps).collect();
        let maps = || {
            stores
                .iter()
                .flat_map(|(trees, sides)| each_map(trees, sides))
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
        let maps: Vec<Arc<ModelPlacements>> = self
            .placements
            .lock()
            .iter()
            .map(|store| Arc::clone(&store.maps))
            .collect();
        for maps in &maps {
            if left.unheard > 0 {
                self.host.sweep(maps, Duration::ZERO, Instant::now());
            }
            maps.remove_workers(&left.addresses);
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
