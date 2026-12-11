//! The trees and placement maps a host lends the engine, and their owner
//! ([`LentTrees`]), which the host makes, holds in a cell of its own and
//! lends through. The engine keeps no tree of its own: it reads its host's.
//!
//! - The owner keeps them in the classic policy's store types, under the
//!   numbers of the spec in force: a model's `index` entry sets its trees'
//!   size and pass cadence, or for a hash index its placement map's holder
//!   lifetime and sweep cadence. The spec's block size is a token tree's page.
//! - A pair's prefills and decodes have token trees of their own, in a map
//!   for each side kept beside each store's own, made at the side's first ask.
//! - A worker the registry removes, whether this process or a mesh peer
//!   removed it, is taken out of the trees and maps by the owner's task.
//! - The engine reads through one object ([`EngineCaches`]): a single
//!   request is lent its model's two trees or its placement map, a side of a
//!   pair its token tree alone, the encode phase nothing.
//!
//! The owner starts, on the runtime it is made on, one task that follows the
//! registry (it ends with the registry, at the first event after the owner
//! is gone, or with that runtime) and one blocking task for each purge. It
//! starts one thread for each store's timer, which ends where a retirement
//! lets the store go, or with the owner. It writes no log line and no
//! series: it hands the host what it has to say ([`TreeWord`]).

use std::{
    collections::BTreeSet,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use kv_index::{
    ModelPlacements, ModelTrees, PlacementMap, TenantId, TokenTree, Tree as StringTree,
};
use parking_lot::{MappedMutexGuard, Mutex, MutexGuard};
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

/// What the owner of the lent trees asks of its host ([`LentTrees`]): its
/// two passes, what it keeps of a tree or map let go, the unnamed model's
/// key, and its words for what the owner says.
///
/// A pass runs on its store's timer thread and a purge's sweep on a blocking
/// thread; the key is asked for a placement map under the owner's lock of its
/// stores, and a tree let go is told inside a store's walk of its trees. So
/// the host calls nothing of the owner from an answer.
pub trait TreeHost: Send + Sync + 'static {
    /// One pass over `trees`, one map of a store: each token tree held to
    /// `max_size` tokens, each string tree to that size in its own unit (its
    /// chars and a weight for each node), as the classic policy's own pass, where
    /// what the host keeps of a tree's size is written. A store's timer calls it
    /// for its own map, then each side's made: a size kept by name alone reads the last.
    fn hold_to_size(&self, trees: &ModelTrees, max_size: usize);

    /// One sweep over every placement map of `maps`, one store's: a holder
    /// touched more than `ttl` before `now` is dropped, and a key left with
    /// none goes with it. It is the classic policy's own sweep, so what the
    /// host keeps of a map's size is written here. A purge behind events
    /// that went unheard calls it at no lifetime.
    fn sweep(&self, maps: &ModelPlacements, ttl: Duration, now: Instant);

    /// A retirement let go of the store that kept `model`'s tree of kind
    /// `tree` ([`LentTrees::retire`]), and its pass with it: the host sets
    /// what it keeps of that tree's size to nothing. The kind lets a host that
    /// keeps a series a kind write none for a kind the model never had. A
    /// side's tree is told as the model's token tree, once for each tree.
    fn tree_let_go(&self, model: &str, tree: LentTree);

    /// A retirement let go of the store that kept `model`'s placement map:
    /// the host sets what it keeps of that map's size to nothing here.
    fn map_let_go(&self, model: &str);

    /// The key the model of the empty id is kept under in a store: the name
    /// the host's classic policy keeps the unnamed model under. Every other
    /// id is kept under itself. The owner asks at every ask for a tree or map
    /// of the empty id and takes one answer for its life: a key answered two
    /// ways stands in two trees. A retirement reads this key as the empty id's too.
    fn unnamed_key(&self) -> &str;

    /// What the owner did, or could not do: the host says `word` in its
    /// own words, at the level it chooses. A later word may come that a
    /// host has no words for yet: the host says that one by the word's
    /// `Debug` form, so no word is lost in silence.
    fn says(&self, word: TreeWord<'_>);
}

/// Which of a model's two lent trees a call of the host speaks of
/// ([`TreeHost::tree_let_go`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LentTree {
    /// The token tree: the prompts sent as token ids.
    Token,
    /// The string tree: the prompts sent as text.
    String,
}

/// What the owner of the lent trees says to its host ([`TreeHost::says`]).
/// Each word names what happened, with its numbers and its names, and the
/// host words it. A later word may come, and a word that carries numbers
/// may carry one more: a host's arm for such a word ends in `..`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TreeWord<'a> {
    /// The owner was made where no runtime is entered: nothing takes a worker
    /// that leaves out of the trees and the placement maps.
    NoRuntime,
    /// A store of placement maps at the longest cadence: no timer drops a key
    /// whose holders are past their lifetime. Said once a store, at its first map.
    #[non_exhaustive]
    NoSweep {
        /// The `index` entries of the hash kind that state the store's
        /// lifetime and cadence, by their keys in the owner's document.
        index: &'a [String],
        /// The store's lifetime of a holder, in seconds.
        ttl_s: u32,
        /// The store's cadence in seconds: the longest.
        sweep_s: u32,
    },
    /// A store of trees of a size under the largest at the longest cadence: no
    /// pass holds its trees to a size. Said once a store, at its first token tree.
    #[non_exhaustive]
    NoSizePass {
        /// The `index` entries of the tree kind that state the store's
        /// size and cadence, by their keys in the owner's document.
        index: &'a [String],
        /// The store's size.
        max_size: u64,
        /// The store's cadence in seconds: the longest.
        sweep_s: u32,
    },
    /// A purge panicked and the task that follows the registry ended: no worker
    /// that leaves is taken out of the trees and the placement maps from here on.
    PurgePanicked,
    /// Events of the registry went unheard: the trees are emptied, and the
    /// placement maps lose every holder touched before the purge.
    #[non_exhaustive]
    Unheard {
        /// How many events went unheard.
        events: u64,
    },
}

/// The owner of the trees the engine is lent: a token tree and a string
/// tree a model, a token tree for each side of a model's pair, and the
/// placement map of a model under a hash index. A host makes it, holds it
/// and lends through it ([`TreeHost`]); the engine reads what it lends
/// through [`EngineCaches`].
#[derive(Debug)]
pub struct LentTrees<H> {
    /// The spec the engine runs and a token tree's page under it
    /// ([`InForce`]), replaced by [`Self::follow`].
    in_force: Mutex<InForce>,
    /// One store for each page, size and cadence the models asked so far take.
    stores: Mutex<Vec<SizedTrees>>,
    /// One store of placement maps for each lifetime and cadence asked so far.
    placements: Mutex<Vec<TimedPlacements>>,
    /// The host. Each store's timer holds it too.
    host: Arc<H>,
}

/// The spec the trees follow and a token tree's page under it, changed
/// ([`LentTrees::follow`]) and read ([`LentTrees::sized_by`]) in one hold.
#[derive(Debug)]
struct InForce {
    /// The document the engine runs: a model's `index` entry sizes its
    /// trees and times its placement map ([`PolicySpec::index_for`]).
    document: PolicySpec,
    /// A token tree's page in tokens: `document`'s block size, handed to the
    /// maker ([`LentTrees::lend`]) and read from each spec followed ([`page_of`]).
    page: usize,
}

/// The block size of `document` as a token tree's page: the stated size or the
/// default, as [`AppliedSpec::block_size`](crate::document::AppliedSpec::block_size) answers it.
fn page_of(document: &PolicySpec) -> usize {
    let size = Gates::of(None, None, document.view.block_size).block_size;
    usize::try_from(size).unwrap_or(usize::MAX)
}

/// The placement maps of the models whose `index` entries state one
/// lifetime and one cadence, with the sweep that bounds them.
#[derive(Debug)]
struct TimedPlacements {
    ttl_s: u32,
    sweep_s: u32,
    maps: Arc<ModelPlacements>,
    /// The sweep on its timer. It ends with the owner.
    _sweep: Option<PeriodicTask>,
}

impl TimedPlacements {
    /// A store of placement maps whose holders live `ttl_s` seconds, swept by
    /// `host` every `sweep_s` seconds ([`TreeHost::sweep`]). The longest
    /// cadence (the routing settings' interval of zero) starts no sweep, where
    /// the classic policy starts a timer of over 136 years: a read still passes
    /// a holder past its lifetime and a write drops it, but nothing bounds the map.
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

/// The token trees a store keeps for a pair's prefills and decodes, a map a
/// side beside its own, under its keys. A side's map is made at the side's
/// first ask, so a store no side asked holds neither, and no pass goes over one.
#[derive(Debug, Default)]
struct SideTrees {
    prefills: OnceLock<ModelTrees>,
    decodes: OnceLock<ModelTrees>,
}

impl SideTrees {
    /// The sides' maps that were made, the prefills' first.
    fn made(&self) -> impl Iterator<Item = &ModelTrees> {
        [&self.prefills, &self.decodes]
            .into_iter()
            .filter_map(OnceLock::get)
    }
}

/// Each map of trees a store keeps: its own, then each side's that was
/// made. The pass, a purge and a retirement walk a store by it.
fn each_map<'a>(own: &'a ModelTrees, sides: &'a SideTrees) -> impl Iterator<Item = &'a ModelTrees> {
    std::iter::once(own).chain(sides.made())
}

/// Which of a store's maps of trees a token tree is asked from.
#[derive(Clone, Copy, Debug)]
enum Kept {
    /// The store's own: the trees of the single requests' models.
    Own,
    /// The trees of the prompts sent to the prefills of a pair.
    Prefills,
    /// The trees of the prompts sent to the decodes of a pair.
    Decodes,
}

/// The trees of the models whose `index` entries state one size and one
/// cadence, at one page, with the pass that holds them to it.
#[derive(Debug)]
struct SizedTrees {
    /// The page of the store's token trees, its sides' too: the page in
    /// force where the store was made.
    page: usize,
    max_size: u64,
    sweep_s: u32,
    trees: Arc<ModelTrees>,
    /// The token trees of a pair's two sides, a map a side.
    sides: Arc<SideTrees>,
    /// Whether the word of a size no pass holds is still owed: the store's
    /// first token tree takes it ([`LentTrees::token_tree_of`]).
    unsaid: bool,
    /// The size pass on its timer. It ends with the owner.
    _size_pass: Option<PeriodicTask>,
}

impl SizedTrees {
    /// Handles of the store's own map of trees and its sides', taken under the
    /// lock of the stores and walked with the lock let go.
    fn maps(&self) -> (Arc<ModelTrees>, Arc<SideTrees>) {
        (Arc::clone(&self.trees), Arc::clone(&self.sides))
    }

    /// A store of trees, a token tree of `page` tokens a page, each held to
    /// `max_size` every `sweep_s` seconds by `host`'s pass over the store's
    /// own map and each side's map made by then ([`TreeHost::hold_to_size`]).
    /// The longest cadence (the routing settings' interval of zero, at which the
    /// classic policy runs no pass) starts none: the trees are held to no size.
    fn new<H: TreeHost>(host: &Arc<H>, page: usize, max_size: u64, sweep_s: u32) -> Self {
        let trees = Arc::new(ModelTrees::new(page));
        let sides = Arc::new(SideTrees::default());
        let size_pass = (sweep_s != u32::MAX).then(|| {
            let (host, trees, sides) = (Arc::clone(host), Arc::clone(&trees), Arc::clone(&sides));
            let max_size = usize::try_from(max_size).unwrap_or(usize::MAX);
            PeriodicTask::spawn(u64::from(sweep_s), "Eviction", move || {
                for map in each_map(&trees, &sides) {
                    host.hold_to_size(map, max_size);
                }
            })
        });
        Self {
            page,
            max_size,
            sweep_s,
            trees,
            sides,
            unsaid: size_pass.is_none() && max_size != u64::MAX,
            _size_pass: size_pass,
        }
    }
}

impl<H: TreeHost> LentTrees<H> {
    /// The owner over `host`, under the numbers of `document`, the spec the
    /// engine runs, whose block size is `page` tokens.
    fn of_document(host: H, document: PolicySpec, page: u32) -> Self {
        let page = usize::try_from(page).unwrap_or(usize::MAX);
        Self {
            in_force: Mutex::new(InForce { document, page }),
            stores: Mutex::new(Vec::new()),
            placements: Mutex::new(Vec::new()),
            host: Arc::new(host),
        }
    }

    /// The owner in `cell`, made by the first call under `document`, whose block
    /// size is `page` tokens: the size its applied form answers
    /// ([`AppliedSpec::block_size`](crate::document::AppliedSpec::block_size)).
    /// A later follow reads the page from its own spec ([`Self::follow`]). Every
    /// later call is handed that owner, whatever it names. The owner makes its
    /// host by `Default`.
    ///
    /// The owner starts the task that takes a worker `workers` lost out of the
    /// trees, on the runtime the call is made on; where none is entered it
    /// starts none and tells the host ([`TreeWord::NoRuntime`]). `workers` is
    /// the worker crate's registry, whose events close with the registry
    /// alone. A [`Members`](crate::engine::Members) subscription can close while
    /// its registry stands, leaving no task to purge, so the maker takes none.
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

    /// Puts the trees of `cell` under `document`, a spec about to be put in
    /// force. An owner that stands follows it ([`Self::follow`]), and the spec
    /// it followed before is answered for a caller whose apply is refused.
    /// Where none stands and the spec reads the prefixes sent to each worker
    /// (`reads`), the owner is made under it ([`Self::lend`], whose host and
    /// `workers` rules hold here); a spec that reads none makes no owner.
    ///
    /// `page` is read where the call makes the owner, and nowhere else: an
    /// owner that stands reads its page from `document`, whether the spec
    /// reads those prefixes or not.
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

    /// Sizes the trees asked from here on by `document`, the spec in force, and
    /// answers the one they were sized by. A model whose `index` entry is unchanged
    /// is handed the map it had, and the tree it had while the page stays; one whose
    /// entry states other numbers is handed that entry's store's tree or map at its
    /// next ask (the engine asks where it builds the model's table again). A table
    /// read before writes the old map until read again, and that store's sweep, if
    /// any, still sets the model's gauge: the gauge reads the store swept last. The page
    /// moves in the same hold, to `document`'s block size whatever the spec reads
    /// ([`AppliedSpec::block_size`](crate::document::AppliedSpec::block_size)): a
    /// model asked behind it is handed that page's store's trees, its string tree
    /// too. A follow lets nothing go (a retirement does), so a follow back behind a
    /// refused apply finds each tree with its prompts.
    pub fn follow(&self, document: PolicySpec) -> PolicySpec {
        let page = page_of(&document);
        std::mem::replace(&mut *self.in_force.lock(), InForce { document, page }).document
    }

    /// Lets go of every store the spec in force names no more: one of trees of
    /// another page, or of a size and cadence no `index` entry (nor the
    /// defaults) states, and one of maps of a lifetime and cadence none states.
    /// Its timer thread ends here, its trees with the last engine table holding
    /// one, and the host sets their gauges to nothing ([`TreeHost::tree_let_go`],
    /// [`TreeHost::map_let_go`]). A store that stays empties, for a model whose
    /// entry now states other numbers, its trees and its sides' at no size
    /// ([`TokenTree::evict_tenant_by_size`]) and its map of every holder; they stay
    /// under its name, a table read before can still write them, and the store's
    /// pass or sweep still sets their gauges. A host calls it behind a pushed
    /// spec's apply, so a store no entry names is not kept for the host's life; a
    /// model back on numbers it had, or on a new block size, starts from empty trees.
    pub fn retire(&self) {
        let (page, (sized, timed)): (usize, (Vec<_>, Vec<_>)) = {
            let in_force = self.in_force.lock();
            let defaults = IndexSpec::default();
            let entries = in_force.document.index.values().chain([&defaults]);
            let numbers = entries
                .map(|entry| {
                    let (max_size, ttl_s, sweep_s) = (entry.max_size, entry.ttl_s, entry.sweep_s);
                    ((max_size, sweep_s), (ttl_s, sweep_s))
                })
                .unzip();
            (in_force.page, numbers)
        };
        // Each store is taken out under its lock and dropped behind it: the drop
        // waits for the timer's thread. A store that stays is copied out and walked
        // behind the lock. A store of another page goes whole, whatever its numbers.
        let (kept, left) = {
            let mut stores = self.stores.lock();
            let (kept, left): (Vec<_>, Vec<_>) =
                std::mem::take(&mut *stores).into_iter().partition(|store| {
                    store.page == page && sized.contains(&(store.max_size, store.sweep_s))
                });
            let lent: Vec<_> = kept
                .iter()
                .map(|store| ((store.max_size, store.sweep_s), store.maps()))
                .collect();
            *stores = kept;
            (lent, left)
        };
        // The gauges are set to nothing behind the drop, where no pass of the
        // store writes them again. The walk at the largest size evicts nothing;
        // a side's tree is told as the store's own token tree is.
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
            let stays = |entry: &IndexSpec| (entry.max_size, entry.sweep_s) == *numbers;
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
            let stays = |entry: &IndexSpec| (entry.ttl_s, entry.sweep_s) == numbers;
            for model in models.iter().filter(|model| !self.takes(model, stays)) {
                if let Some(map) = maps.get(model) {
                    map.clear();
                }
            }
        }
    }

    /// Whether the model a store keeps under `key` takes that store still:
    /// whether `stays` holds of its `index` entry in the document in force
    /// ([`Self::entry_of`]). The unnamed model's key is the empty name's
    /// too ([`TreeHost::unnamed_key`]), and either name's entry keeps it.
    fn takes(&self, key: &str, stays: impl Fn(&IndexSpec) -> bool) -> bool {
        let unnamed = (key == self.host.unnamed_key()).then_some("");
        let mut names = [Some(key), unnamed].into_iter().flatten();
        names.any(|model| stays(&self.entry_of(model)))
    }

    /// The key `model` is kept under in a store: the id itself, and for
    /// the empty id the key the host names ([`TreeHost::unnamed_key`]).
    fn key_of<'a>(&'a self, model: &'a str) -> &'a str {
        if model.is_empty() {
            self.host.unnamed_key()
        } else {
            model
        }
    }

    /// Whether the page in force, a token tree's asked from here on
    /// ([`Self::follow`]), is `block_size` tokens. A tree of a store of the
    /// page before keeps its own page until a retirement lets the store go.
    pub fn pages_by(&self, block_size: u32) -> bool {
        usize::try_from(block_size).is_ok_and(|size| size == self.in_force.lock().page)
    }

    /// The number of the spec the trees are sized by.
    #[cfg(any(test, feature = "test-util"))]
    pub fn follows(&self) -> u64 {
        self.in_force.lock().document.generation
    }

    /// The lock of the stores of trees, held: a retirement waits there.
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

    /// The `index` entry of `model` in the document in force at the ask
    /// ([`Self::follow`]), or the entry's defaults where that document
    /// writes none for it. An ask reads it under the lock of its stores
    /// ([`Self::store_of`] says why), so that lock is the outer of the two:
    /// nothing takes a store's lock under the document's.
    fn entry_of(&self, model: &str) -> IndexSpec {
        self.sized_by(model).1
    }

    /// The page in force and `model`'s `index` entry ([`Self::entry_of`]), read
    /// in one hold so an ask finds its store by one spec's page and numbers.
    fn sized_by(&self, model: &str) -> (usize, IndexSpec) {
        let in_force = self.in_force.lock();
        let entry = in_force.document.index_for(model);
        let entry = entry.map_or_else(IndexSpec::default, |(_, entry)| entry.clone());
        (in_force.page, entry)
    }

    /// The placement map of `model`, made at its first ask in the store of its
    /// entry's lifetime and cadence ([`Self::entry_of`]). A store made here with no
    /// sweep sends [`TreeWord::NoSweep`], naming the hash entries of those numbers in
    /// the spec read again behind the lock. Either read may find another spec than
    /// the engine's, so the map may be timed by an entry of either kind and the word name none.
    fn placement_map_of(&self, model: &str) -> Arc<PlacementMap> {
        // The model's entry is read under the stores' lock, as a tree's
        // store reads it ([`Self::store_of`]).
        let mut stores = self.placements.lock();
        let IndexSpec { ttl_s, sweep_s, .. } = self.entry_of(model);
        let found = stores
            .iter()
            .position(|store| store.ttl_s == ttl_s && store.sweep_s == sweep_s);
        let at = found.unwrap_or_else(|| {
            stores.push(TimedPlacements::new(&self.host, ttl_s, sweep_s));
            stores.len() - 1
        });
        let map = stores[at].maps.get_or_new(self.key_of(model));
        // A store made here with no sweep owes its word.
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
                        && entry.ttl_s == ttl_s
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

    /// The token tree of `model` in the map `kept` names, made at its first ask (a
    /// side's map too) in the store of its size and cadence ([`Self::store_of`]): a
    /// single request's tree and the two sides' are three, each held to the store's
    /// size on its own. A store's first token tree sends the word it owes
    /// ([`TreeWord::NoSizePass`]), naming the tree entries of its numbers then in force.
    fn token_tree_of(&self, model: &str, kept: Kept) -> Arc<TokenTree> {
        let mut store = self.store_of(model);
        let (page, max_size, sweep_s) = (store.page, store.max_size, store.sweep_s);
        // The store's first token tree takes the word the store owes.
        let unheld = std::mem::take(&mut store.unsaid);
        let (trees, sides) = store.maps();
        // The tree is looked up and the word is said with the lock let
        // go: a decision that builds a model's table asks for its tree
        // under it.
        drop(store);
        let side = match kept {
            Kept::Own => None,
            Kept::Prefills => Some(&sides.prefills),
            Kept::Decodes => Some(&sides.decodes),
        };
        // A side's map is made here, of the store's page as the store
        // holds it: the page in force can have moved since the store was
        // found.
        let map = side.map_or(&*trees, |side| side.get_or_init(|| ModelTrees::new(page)));
        let tree = map.token_tree_or_new(self.key_of(model));
        if unheld {
            // A tree is asked for under the tree kind alone: a hash entry is not
            // named. The spec is read behind the store's drop: no ask waits for
            // the host's line.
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

    /// The string tree of `model`, made at its first ask in the store of its
    /// token tree. The engine asks when it builds a model's table, whatever
    /// the model's index holds.
    fn string_tree_of(&self, model: &str) -> Arc<StringTree> {
        let trees = Arc::clone(&self.store_of(model).trees);
        trees.string_tree_or_new(self.key_of(model))
    }

    /// The store of `model`'s page, size and cadence in force ([`Self::sized_by`]),
    /// made at the first ask for them and handed under the stores' lock: a caller
    /// takes what it reads and lets the lock go before it looks a tree up. The
    /// entry and page are read under that lock, so an ask stands whole on one side
    /// of a retirement; read ahead of the lock, they could remake a store it just let go.
    fn store_of(&self, model: &str) -> MappedMutexGuard<'_, SizedTrees> {
        let mut stores = self.stores.lock();
        let (page, entry) = self.sized_by(model);
        let (max_size, sweep_s) = (entry.max_size, entry.sweep_s);
        let found = stores.iter().position(|store| {
            store.page == page && store.max_size == max_size && store.sweep_s == sweep_s
        });
        let at = found.unwrap_or_else(|| {
            stores.push(SizedTrees::new(&self.host, page, max_size, sweep_s));
            stores.len() - 1
        });
        MutexGuard::map(stores, |stores| &mut stores[at])
    }

    /// Starts on `runtime` the task that takes a worker the registry lost out of
    /// the trees ([`Self::forget_the_removed`]), holding them weakly. Removals that
    /// wait together are one purge, and unheard events, which may hold one, a purge
    /// of every address; no other event purges. A purge runs on a
    /// blocking thread, and the task reads no event until it ends.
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
                // A purge that panicked is this task's last: the size pass
                // alone bounds the trees from here on, and a map keeps a
                // worker that left until its holder's lifetime ends.
                if let Err(ended) = purge.await {
                    if ended.is_panic() {
                        host.says(TreeWord::PurgePanicked);
                    }
                    return;
                }
            }
        });
    }

    /// Takes the workers `left` names out of every tree and placement map, even
    /// where a worker stands at the address again by now: its cache may not have
    /// outlived the one that left. Behind unheard events every prompt leaves every
    /// tree and every holder touched before now its map ([`Left::purge`]). A
    /// decision under way at the leaving can still write the worker behind the purge.
    fn forget_the_removed(&self, left: &Left) {
        if let Some(events) = left.unheard() {
            self.host.says(TreeWord::Unheard { events });
        }
        // The stores are copied out and the lock let go first: a purge walks a
        // tree up to three times a worker, and a table's build asks under this lock.
        let stores: Vec<_> = self.stores.lock().iter().map(SizedTrees::maps).collect();
        // Each store's own map, and each side's map that was made.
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
        // Behind unheard events a holder written before this instant leaves; one a decision
        // writes meanwhile stays: a map passes it while no worker stands at its address, names
        // it for one registered there again, and drops it at its key's next use past its lifetime.
        let maps: Vec<Arc<ModelPlacements>> = self
            .placements
            .lock()
            .iter()
            .map(|store| Arc::clone(&store.maps))
            .collect();
        for maps in &maps {
            left.purge(
                || {
                    self.host.sweep(maps, Duration::ZERO, Instant::now());
                },
                |worker| maps.remove_worker(worker),
            );
        }
    }
}

/// What the registry's events of one wake ask of the trees.
#[derive(Debug, Default)]
struct Left {
    /// The addresses of the workers a removal took away.
    addresses: Vec<String>,
    /// How many events went unheard: a removal may be among them.
    unheard: u64,
}

impl Left {
    /// Notes `event`: a removal names the address that left. No other event
    /// takes a worker away, so a worker replaced at its address keeps what the
    /// trees and maps hold for it, for a model it no longer serves too.
    fn note(&mut self, event: &WorkerEvent) {
        if let WorkerEvent::Removed { worker, .. } = event {
            self.addresses.push(worker.url().to_owned());
        }
    }

    /// Notes that `events` went unheard. A removal may be among them, and
    /// no event that was heard names the worker it took.
    fn missed(&mut self, events: u64) {
        self.unheard += events;
    }

    /// How many events went unheard, where any did: what the host is told
    /// ahead of the purge of every address.
    fn unheard(&self) -> Option<u64> {
        (self.unheard > 0).then_some(self.unheard)
    }

    fn asks_for_a_purge(&self) -> bool {
        self.unheard > 0 || !self.addresses.is_empty()
    }

    /// The purge of one tree, of either kind, or of one store of placement maps:
    /// behind unheard events `empty` (a tree's size pass at no size, one pass where
    /// a purge by name makes up to three an address; the maps' sweep at no
    /// lifetime), then `forget` of each named address. In a tree `empty` leaves no
    /// prompt written meanwhile uncounted, and each address not named listed.
    fn purge(&self, empty: impl FnOnce(), forget: impl Fn(&TenantId)) {
        if self.unheard > 0 {
            // A tree's own `clear` asks for no writer beside it. This
            // call may run beside the size pass's own: the second of
            // the two to take a worker out of a node debits nothing.
            empty();
        }
        // Behind an eviction a named address's count reads zero, and
        // the purge drops its entries alone.
        for address in &self.addresses {
            forget(&TenantId::from(address.as_str()));
        }
    }
}

/// What a host answers the engine of its workers' caches, as one object. It
/// holds the host's indexes of cache events (`E`), and the trees and
/// placement maps the host lends through their owner ([`LentTrees`]).
pub struct EngineCaches<E, H> {
    /// The host's indexes of cache events, where its process keeps them.
    events: Option<Arc<E>>,
    /// The cell of the lent trees and maps, filled where a spec put in force
    /// first reads sent prefixes; the engine reads it at a table's next build.
    trees: Arc<OnceLock<Arc<LentTrees<H>>>>,
}

impl<E, H> EngineCaches<E, H> {
    /// The one object over `events` and the cell `trees`. `later` says that a
    /// later spec can fill the cell: the host holds a maker of later specs, or
    /// a controller can push it one. `None`, and the engine is handed nothing,
    /// where there are no indexes of cache events, no trees and no later spec.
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

    /// The string tree of a single request's model, for a request the
    /// host holds as text. A pair's sides are lent none: a side walks no
    /// string tree.
    fn string_tree(&self, model: &str, phase: Phase) -> Option<Arc<StringTree>> {
        match phase {
            Phase::Single => Some(self.trees.get()?.string_tree_of(model)),
            Phase::Prefill | Phase::Decode | Phase::Encode => None,
        }
    }

    /// The placement map of a single request's model: a pair's sides are lent none.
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
