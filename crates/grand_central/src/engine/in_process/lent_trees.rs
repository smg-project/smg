//! The trees and placement maps a host lends the engine, and their owner:
//! a host's own, which the engine holds nothing of.
//!
//! The engine keeps no tree of the prompts a process sent. It reads its
//! host's, through the one object the host hands it ([`CacheIndexes`]).
//! Where the engine places every request a host makes no classic policy
//! object, so no policy keeps those trees. An owner of them stands in a
//! policy's place ([`LentTrees`]). The host makes it, holds it in a cell of
//! its own and lends through it. It is made where a document put in force
//! first reads the prefixes sent to each worker: at the engine's start, or
//! behind a later document.
//!
//! The owner keeps the trees in the store type the classic policy keeps its
//! own in, under the numbers of the document in force. Its block size is a
//! token tree's page, and a model's `index` entry states the size its trees
//! are held to and how often. A store keeps the page it was made with. A
//! document that follows with another block size moves the page, and a
//! retirement lets the stores of the page before go
//! ([`LentTrees::retire`]). The one size holds a token tree in tokens and
//! a string tree in its own unit: its chars and a weight for each node a
//! worker stands on. The classic policy's one setting does the same, and
//! the host's own pass holds a tree to it ([`TreeHost::hold_to_size`]).
//!
//! A worker the registry lost is taken out of the trees by the owner's own
//! task, which follows the registry's events. The registry sends one for
//! every removal. So a worker a mesh peer's word took away leaves the trees
//! as one this process removed does. The engine calls a tree's match and
//! nothing else.
//!
//! A model whose `index` entry is a hash index is lent a placement map in
//! its trees' place, in the store type the classic policy keeps its own in.
//! The entry states how long a holder lives in it and how often it is
//! swept, and the host's own sweep bounds it ([`TreeHost::sweep`]). A
//! worker the registry lost leaves the maps by the same task. The engine
//! reads a head's live holders and writes the worker it picked, and nothing
//! else.
//!
//! A pair's sides have token trees of their own: one of the prompts sent
//! to a model's prefills and one of those sent to its decodes. A store
//! keeps a map of trees for each side beside its own, of the same store
//! type and under the same keys. Each is made at its side's first ask. The
//! pass, the task that follows the registry and a retirement go over each
//! map that was made. What a host keeps of a tree's size by its model's
//! name is then written by the pass over the map that ran last.
//!
//! The engine is handed one object for what its host's process knows of
//! the workers' caches ([`EngineCaches`]): the host's indexes of cache
//! events, these trees and these maps. A single request's decision is lent
//! its model's two trees or its placement map. A side of a pair is lent
//! its token tree and nothing else, and the encode phase is lent nothing.
//!
//! WHAT THE OWNER STARTS. The engine starts nothing: its one task is handed
//! to its host, which spawns it. The owner starts three things for its
//! host. One task follows the registry, on the runtime the owner is made
//! on. It ends with the registry, at the first event after the owner is
//! gone, or with that runtime. One blocking task runs each purge, on the
//! same runtime. It ends with the purge. One thread runs each store's
//! timer. It ends where a retirement lets the store go, or with the owner.
//!
//! The owner writes no log line and no series. What a host keeps of a
//! tree's size it writes in its own two passes, and what the owner has to
//! say it hands the host as a value ([`TreeWord`]).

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
    engine::{external_prefix::ExternalPrefixCache, view::Phase},
    policies::cache_aware::Gates,
};

/// What the owner of the lent trees asks of its host ([`LentTrees`]). It
/// asks for the host's own two passes, and for what the host keeps of a
/// tree or a map a retirement let go. It asks for the key the host
/// keeps the unnamed model under, and for the host's words for what
/// the owner says.
///
/// A pass runs on its store's timer, a thread of the store's own, and a
/// purge calls the sweep on a blocking thread of the runtime. The key is
/// asked under the owner's lock of its stores, and a tree let go is told
/// inside the store's walk of its trees. So the host calls nothing of the
/// owner from an answer.
pub trait TreeHost: Send + Sync + 'static {
    /// One pass over every tree of `trees`, a map of trees of one of the
    /// owner's stores. Each token tree is held to `max_size` tokens and
    /// each string tree to that size in its own unit. It is the pass the
    /// host's classic policy runs over its own trees. So what the host
    /// keeps of a tree's size is written here, in one place for both
    /// keepers. A store's timer calls it for the store's own map and then
    /// for each side's map that was made. A host that keeps a size by the
    /// model's name alone reads the map called last.
    fn hold_to_size(&self, trees: &ModelTrees, max_size: usize);

    /// One sweep over every placement map of `maps`, a store of the
    /// owner's. A holder touched more than `ttl` before `now` is dropped,
    /// and a key left with none goes with it. It is the sweep the host's
    /// classic policy runs over its own map, so what the host keeps of a
    /// map's size is written here. A purge behind events that went unheard
    /// calls it at no lifetime.
    fn sweep(&self, maps: &ModelPlacements, ttl: Duration, now: Instant);

    /// A retirement let go of the store that kept `model`'s tree of this
    /// kind ([`LentTrees::retire`]). The store's pass ended with it, so
    /// nothing writes what the host keeps of that tree's size again: the
    /// host sets it to nothing here. The call carries the tree's kind, so
    /// a host that keeps a series a kind writes none for a kind the model
    /// never had. A tree of a side of the model's pair is told as the
    /// model's token tree, by the model's name alone. A model whose sides
    /// had trees in that store is told once for each tree.
    fn tree_let_go(&self, model: &str, tree: LentTree);

    /// A retirement let go of the store that kept `model`'s placement map:
    /// the host sets what it keeps of that map's size to nothing here.
    fn map_let_go(&self, model: &str);

    /// The key the model of the empty id is kept under in a store: the
    /// name the host's classic policy keeps the unnamed model under. Every
    /// other id is kept under itself, and the host is not asked: a
    /// retirement reads a model's `index` entry by the key it is kept
    /// under. The owner asks at every ask for a tree or a map of the empty
    /// id, and takes one answer for its whole life. A key answered two ways
    /// stands in two trees. A retirement reads a model kept under this key
    /// as the empty id's too.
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
    /// The owner was made where no runtime is entered: no task follows the
    /// registry, so nothing takes a worker that leaves out of the trees
    /// and the placement maps.
    NoRuntime,
    /// A store of placement maps stands at the longest cadence, at which
    /// no sweep starts: no timer drops a key whose holders are past their
    /// lifetime. Said once a store, where its first map is lent.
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
    /// A store of trees of a size under the largest stands at the longest
    /// cadence, at which no size pass starts: its trees are held to no
    /// size. Said once a store, where its first token tree is lent.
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
    /// A purge panicked, and the task that follows the registry ended with
    /// it: no worker that leaves is taken out of the trees and the
    /// placement maps from here on.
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
/// tree a model, and a token tree for each side of a model's pair. It owns
/// the placement map of a model under a hash index too. It is a host's own:
/// the host makes it, holds it and lends through it, over what the owner
/// asks of it ([`TreeHost`]). The engine holds nothing of it, and reads
/// what it lends through the one object the host hands it
/// ([`EngineCaches`]).
#[derive(Debug)]
pub struct LentTrees<H> {
    /// The document the engine runs, with a token tree's page under it
    /// ([`InForce`]). A document a worker's label puts in force takes its
    /// place, and so does a spec a controller pushed ([`Self::follow`]).
    in_force: Mutex<InForce>,
    /// One store for each page, size and cadence the models asked so far
    /// take.
    stores: Mutex<Vec<SizedTrees>>,
    /// One store of placement maps for each lifetime and cadence the
    /// models asked so far take.
    placements: Mutex<Vec<TimedPlacements>>,
    /// The host: its two passes, what it keeps of a tree or a map let go,
    /// its key of the unnamed model and its words. Each store's timer holds
    /// it too.
    host: Arc<H>,
}

/// The document the trees follow and a token tree's page under it. The two
/// change in one hold of their lock ([`LentTrees::follow`]), and an ask
/// reads its model's entry and the page in one hold
/// ([`LentTrees::sized_by`]).
#[derive(Debug)]
struct InForce {
    /// The document the engine runs: a model's `index` entry sizes its
    /// trees and times its placement map ([`PolicySpec::index_for`]).
    document: PolicySpec,
    /// A token tree's page in tokens: the block size of `document`. The
    /// owner's maker is handed it beside its document
    /// ([`LentTrees::lend`]), and every follow reads it from the document
    /// it is handed ([`page_of`]). Every document of a process's own
    /// making states one block size. The settings' builder holds one for
    /// the sides of a document, a label's among them, and refuses a label
    /// that names another. So in a process whose maker was handed its
    /// document's block size, the page moves under a controller's pushed
    /// spec alone.
    page: usize,
}

/// The block size of `document` as a token tree's page: the stated size,
/// or the default where the document states none. It is the size the
/// document's applied form answers
/// ([`AppliedSpec::block_size`](crate::document::AppliedSpec::block_size)).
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
    /// A store of placement maps whose holders live `ttl_s` seconds, swept
    /// by `host`'s sweep every `sweep_s` seconds ([`TreeHost::sweep`]). A
    /// holder past its lifetime and a key left with none are dropped, and
    /// the host sets each model's gauge. The document's longest cadence
    /// spawns no sweep, as it spawns no size pass. A read still passes a
    /// holder past its lifetime and a write drops it, so such a map answers
    /// the same and is bounded by nothing. The routing settings write that
    /// cadence for an interval of zero, and an interval of that many
    /// seconds reads the same. The classic policy starts a timer there, of
    /// over 136 years, and this store starts none.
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

/// The token trees a store keeps for the two sides of a pair, beside its
/// own map of trees. They are a map for the prefills and one for the
/// decodes, each of the store's own type and under the store's own keys. A
/// side's map is made at the side's first ask, so a store no side asked
/// holds neither, and no pass goes over one.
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
    /// The store's own map of trees and its sides', as handles of their
    /// own. A caller takes them under the lock of the stores and walks
    /// them with the lock let go.
    fn maps(&self) -> (Arc<ModelTrees>, Arc<SideTrees>) {
        (Arc::clone(&self.trees), Arc::clone(&self.sides))
    }

    /// A store of trees, a token tree of `page` tokens a page, each held to
    /// `max_size` by `host`'s pass every `sweep_s` seconds
    /// ([`TreeHost::hold_to_size`]). A token tree is held to that many
    /// tokens, a string tree to that size in its own unit (its chars and a
    /// weight for each node). The document's longest cadence spawns no
    /// pass: the routing settings' interval of zero is written as that
    /// cadence, and the classic policy runs no pass at that interval. A
    /// store with no pass holds its trees to no size, whatever `max_size`
    /// reads. The pass goes over the store's own map and over each side's
    /// map that was made by then, each a call of the host's.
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
    /// The owner over `host`, under the numbers of `document`, the document
    /// the engine runs, whose block size is `page` tokens. The document the
    /// routing settings mean states the settings' own numbers, so the trees
    /// take them as the classic policy's do. A supplied document states its
    /// own.
    fn of_document(host: H, document: PolicySpec, page: u32) -> Self {
        let page = usize::try_from(page).unwrap_or(usize::MAX);
        Self {
            in_force: Mutex::new(InForce { document, page }),
            stores: Mutex::new(Vec::new()),
            placements: Mutex::new(Vec::new()),
            host: Arc::new(host),
        }
    }

    /// The owner in `cell`. The first call makes it under the numbers of
    /// `document`, whose block size is `page` tokens: the size the
    /// document's applied form answers
    /// ([`AppliedSpec::block_size`](crate::document::AppliedSpec::block_size)).
    /// A later follow reads the page from its own document
    /// ([`Self::follow`]), so an owner made with another page has it moved
    /// by its first follow. Every later call is handed that owner,
    /// whatever it names.
    ///
    /// The owner makes its host itself, by `Default`. A host whose answers
    /// hold state of its own has no public maker yet.
    ///
    /// The owner is made with the task that takes a worker `workers` lost
    /// out of the trees, on the runtime the call is made on. A host's start
    /// of the engine runs on one, and so does a registration. Where none is
    /// entered no task is started, nothing takes a worker out of the trees
    /// or the placement maps, and the host is told so
    /// ([`TreeWord::NoRuntime`]).
    ///
    /// `workers` is the worker crate's registry, by its own type. Its
    /// events close with the registry alone, so the task follows it for as
    /// long as it stands. A registry of another type can hand a
    /// subscription that closes while the registry stands
    /// ([`Members`](crate::engine::Members)). Behind such a close
    /// nothing would take a worker that leaves out of the trees. So the
    /// maker takes no such registry, and a host of one has no maker yet.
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

    /// Puts the trees of `cell` under `document`, a document about to be
    /// put in force: a worker's label's, or a spec a controller pushed. An
    /// owner that stands follows it ([`Self::follow`]), and the document it
    /// followed before is answered for a caller whose apply is refused.
    /// Where none stands and the document reads the prefixes sent to each
    /// worker (`reads`), the owner is made under it ([`Self::lend`]). The
    /// first document in force to read them is then a later one. A document
    /// that reads none makes no owner.
    ///
    /// `page` is read where the call makes the owner, and nowhere else: an
    /// owner that stands reads its page from `document`, whether the
    /// document reads those prefixes or not.
    ///
    /// An owner made here makes its host itself, by `Default`, as one made
    /// by [`Self::lend`] does. A host whose answers hold state of its own
    /// has no public maker yet. `workers` is the worker crate's registry,
    /// as there.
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

    /// Sizes the trees asked from here on by `document`, the document in
    /// force, and answers the one they were sized by. A model whose `index`
    /// entry stands as it stood is handed the tree it had. A model whose
    /// entry states another size or cadence under `document` is handed the
    /// tree of that entry's store at its next ask. The engine asks where it
    /// builds the model's table again. A placement map is timed the same
    /// way, by the entry's lifetime and cadence at the ask. The store a
    /// model leaves keeps the map it had. A table the engine read before
    /// the change still writes it, until that table is read again, and a
    /// model timed the first way again is handed it again. That store's
    /// sweep, where it has one, drops its holders as their lifetime ends
    /// and still sets the model's gauge by it, beside the new store's. The
    /// gauge then reads the store swept last. Every document of a process's
    /// own making comes from its one configuration, whose sides share one
    /// index entry: the settings time a model one way for its life. A
    /// controller's pushed spec can write a model's entry anew. Behind its
    /// apply the stores it leaves are let go, and a store that stays is
    /// emptied of what it held for a model that left it ([`Self::retire`]).
    ///
    /// A token tree's page moves with the document. From here on it is
    /// `document`'s own block size, the stated one or the default where it
    /// states none, as its applied form answers it
    /// ([`AppliedSpec::block_size`](crate::document::AppliedSpec::block_size)),
    /// whatever the document reads. The two change in one hold of their
    /// lock. A model asked behind a follow of another block size is handed
    /// the trees of that page's store, made empty at its first ask. They
    /// are its token tree, each side's, and its string tree, which takes no
    /// page and stands in the store of the token tree. A follow lets
    /// nothing go. The stores of the page before keep their trees until a
    /// retirement, so a follow back, behind a refused apply, finds each
    /// tree with its prompts.
    pub fn follow(&self, document: PolicySpec) -> PolicySpec {
        let page = page_of(&document);
        std::mem::replace(&mut *self.in_force.lock(), InForce { document, page }).document
    }

    /// Lets go of every store the document in force names no more. There
    /// are three kinds. The first is a store of trees whose size and
    /// cadence no `index` entry of that document states, nor the entry's
    /// defaults. The second is a store of trees of another page than that
    /// document's, which goes whole. The third is a store of placement maps
    /// whose lifetime and cadence no entry states, nor the entry's
    /// defaults. A store's timer ends here, with its thread, and its trees
    /// go with the last table of the engine that still holds one. The
    /// store's pass sets its models' gauges no more, so the host sets each
    /// to nothing here, behind the drop ([`TreeHost::tree_let_go`],
    /// [`TreeHost::map_let_go`]). A model that took another store reads its
    /// own numbers again at that store's next pass.
    ///
    /// A store that stays, for another model's entry, is emptied of what it
    /// holds for a model that left it: one whose own entry states other
    /// numbers now. The model's two trees are emptied by the size pass's
    /// own call at no size ([`TokenTree::evict_tenant_by_size`]), as a
    /// purge empties a tree. The tree of each side of its pair is emptied
    /// the same way, and its placement map loses every holder. So what a
    /// model keeps stands in one store of each kind: the one its entry
    /// names. The emptied tree and map stay under the model's name, since a
    /// store takes no model out. A table the engine read before the change
    /// can still write a prompt there, which the store bounds as it bounds
    /// every tree. The store's pass still sets the model's gauges, by the
    /// emptied tree, beside the pass of the store the model took: such a
    /// gauge reads the pass that ran last.
    ///
    /// A host calls it behind the apply of a spec its controller pushed,
    /// and behind nothing else. A push can write a model's entry anew each
    /// time, and state another block size. Without a retirement, each page,
    /// size and cadence a model took would keep its prompts, its store and
    /// its timer for the host's life. A model whose entry goes back to
    /// numbers it had starts from an empty tree, and so does every model
    /// behind a push of another block size. A spec a worker's label builds
    /// leaves no store behind ([`Self::follow`]).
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
        // Each store is taken out under its lock and dropped behind it: the
        // drop waits for the timer's thread, and no ask waits with it. A
        // store that stays is copied out there and walked behind the lock,
        // as a purge walks it. A store of another page than the one in
        // force goes whole, whatever its numbers.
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
        // A store that is let go sets its models' gauges no more: its pass
        // ends with it. They are set to nothing behind the drop, where no
        // pass of the store writes them again. A store's walk by name is
        // its size pass's own: at the largest size it evicts nothing. A
        // side's map holds token trees alone, and its model is told as the
        // store's own is.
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
        // The maps' gauge the same way. A store's walk by name is its
        // sweep's own: at the longest lifetime it drops no holder.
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
    /// The host names that one key and no other, so a retirement reads a
    /// model's `index` entry by the key it finds ([`Self::takes`]).
    fn key_of<'a>(&'a self, model: &'a str) -> &'a str {
        if model.is_empty() {
            self.host.unnamed_key()
        } else {
            model
        }
    }

    /// Whether the page in force is `block_size` tokens: the page of a
    /// token tree asked from here on. It is the page the owner was made
    /// with, and behind a follow the block size of the document followed
    /// ([`Self::follow`]). A tree of a store of the page before keeps its
    /// own page until a retirement lets the store go.
    pub fn pages_by(&self, block_size: u32) -> bool {
        usize::try_from(block_size).is_ok_and(|size| size == self.in_force.lock().page)
    }

    /// The number of the document the trees are sized by: for a case that
    /// reads which spec they follow.
    #[cfg(any(test, feature = "test-util"))]
    pub fn follows(&self) -> u64 {
        self.in_force.lock().document.generation
    }

    /// The lock of the stores of trees, held: for a case that makes a
    /// retirement wait there ([`Self::retire`]).
    #[cfg(any(test, feature = "test-util"))]
    pub fn hold_stores(&self) -> impl Drop + '_ {
        self.stores.lock()
    }

    /// How many maps of trees the stores made for a pair's sides, one at a
    /// side's first ask: for a case that reads which sides asked.
    #[cfg(any(test, feature = "test-util"))]
    pub fn side_maps(&self) -> usize {
        let stores = self.stores.lock();
        stores.iter().map(|store| store.sides.made().count()).sum()
    }

    /// The token tree of `model`, as the engine is lent it: for a case that
    /// reads or fills a lent tree.
    #[cfg(any(test, feature = "test-util"))]
    pub fn token_tree(&self, model: &str) -> Arc<TokenTree> {
        self.token_tree_of(model, Kept::Own)
    }

    /// The string tree of `model`, as the engine is lent it: for a case
    /// that reads or fills a lent tree.
    #[cfg(any(test, feature = "test-util"))]
    pub fn string_tree(&self, model: &str) -> Arc<StringTree> {
        self.string_tree_of(model)
    }

    /// The placement map of `model`, as the engine is lent it: for a case
    /// that reads or fills a lent map.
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

    /// The page in force and `model`'s `index` entry ([`Self::entry_of`]),
    /// read in one hold of the document's lock. A follow changes the two
    /// together, so an ask finds its store by the page and the numbers of
    /// one document.
    fn sized_by(&self, model: &str) -> (usize, IndexSpec) {
        let in_force = self.in_force.lock();
        let entry = in_force.document.index_for(model);
        let entry = entry.map_or_else(IndexSpec::default, |(_, entry)| entry.clone());
        (in_force.page, entry)
    }

    /// The placement map of `model`, made at its first ask: every later ask
    /// under the same `index` entry is handed the same map. It stands with
    /// the maps of its lifetime and its cadence, a store made at the first
    /// ask for a map of that lifetime and cadence ([`Self::entry_of`]). The
    /// engine asks when it builds a model's table under a hash index, not
    /// for a request.
    ///
    /// The first map of a store that starts no sweep
    /// ([`TimedPlacements::new`]) is lent with one word to the host that
    /// says so ([`TreeWord::NoSweep`]). The word names the `index` entries
    /// of the hash kind that state that lifetime and that cadence in this
    /// owner's document. The document is read twice: for the model's
    /// entry, which times the map, and once the store is made, for the
    /// word's names. The engine asks under an entry of the hash kind in the
    /// document it decides by. Another may be in force here at either read
    /// ([`Self::follow`]). The map is then timed by an entry of either
    /// kind, and the word names the hash entries of the document its own
    /// read finds. It can name none.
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

    /// The token tree of `model` in the map `kept` names, made at its
    /// first ask: every later ask under the same `index` entry is handed
    /// the same tree. It stands with the trees of its size and its cadence
    /// ([`Self::store_of`]). A side's tree stands in the side's own map of
    /// that store, which its first ask makes. A single request's tree and
    /// the two sides' are three trees, each held to the store's size on its
    /// own. The engine asks when it builds a model's table, not for a
    /// request.
    ///
    /// The first token tree of a size under the largest that no pass holds
    /// ([`SizedTrees::new`]) is lent with one word to the host that says so
    /// ([`TreeWord::NoSizePass`]). The word names the `index` entries of
    /// the tree kind that state that size and that cadence in the document
    /// in force when it is said. Under an entry of the hash kind no tree is
    /// asked for.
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
            // Entries of one size and one cadence share the store, and a
            // tree is asked for under the tree kind alone: an entry of the
            // hash kind is not named. The document is read behind the drop
            // of the store: no ask waits for the host's line.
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

    /// The string tree of `model`, for the prompts sent as text. It is made
    /// at its first ask, handed again at every later one, and kept in the
    /// store that keeps the model's token tree. The engine asks when it
    /// builds a model's table, whatever the model's index holds.
    fn string_tree_of(&self, model: &str) -> Arc<StringTree> {
        let trees = Arc::clone(&self.store_of(model).trees);
        trees.string_tree_or_new(self.key_of(model))
    }

    /// The store of the trees of `model`'s size and cadence at the page in
    /// force, made at the first ask for a tree of that page, size and
    /// cadence. The size and the cadence are the model's `index` entry of
    /// the document in force at the ask, and the page is that document's
    /// ([`Self::sized_by`]). It is handed under the lock of the stores: a
    /// caller takes what it reads of the store and lets the lock go before
    /// it looks a tree up.
    ///
    /// The entry and the page are read under that lock. A retirement takes
    /// the lock for the stores it lets go, behind the document it lets them
    /// go by ([`Self::retire`]). So an ask stands whole on one side of it.
    /// Ahead of it, the store the ask makes is the retirement's to let go.
    /// Behind it, the ask reads the document in force. An ask that read its
    /// entry ahead of the lock could make a store again, with its timer, by
    /// numbers the retirement had just let go.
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

    /// Starts the task that takes a worker the registry lost out of the
    /// trees, on `runtime`. It wakes on the registry's events, and at a
    /// removal it purges ([`Self::forget_the_removed`]). The registry sends
    /// the event for every removal, whichever way the worker left. A worker
    /// leaves by a removal of this process's, or by a mesh peer's word,
    /// which runs no step of a removal here. The events that wait together
    /// are one purge. Events the task did not hear may hold a removal, so
    /// they are one too, of every address. A registration, a replacement
    /// and a status change purge nothing. A purge walks a tree for each
    /// worker that left, so it runs off the runtime's own threads, and the
    /// task reads no event until it ends.
    ///
    /// The task holds the trees weakly, and of the registry its events
    /// alone. It ends with the registry, at the first event after the
    /// trees are gone, or with its runtime.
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

    /// Takes the workers `left` says left out of every tree and every
    /// placement map. No decision made behind its leaving writes a worker
    /// again. So the size pass alone would keep its prompts for good, and
    /// a map would name it a holder until its lifetime ends. A decision
    /// under way at the leaving can still write the worker behind the
    /// purge, as the classic policy's can. That policy writes behind its
    /// pick, and its own purge of a removed worker runs beside that write.
    /// A map passes such a holder while no worker stands at its address,
    /// and names it for a worker registered there again inside the holder's
    /// lifetime. Past that lifetime the key's next read, write or sweep
    /// drops it.
    ///
    /// An address a removal named leaves, and nobody is asked: it leaves
    /// whether or not a worker is registered under it again by now. The
    /// purge runs behind the removal's event. A worker registered at the
    /// address again is named by the old entries until the purge has run,
    /// and behind it by none but one such a decision wrote. Its cache may
    /// not have outlived the worker that left.
    ///
    /// Where events went unheard, every prompt leaves every tree, and the
    /// host is told so ([`TreeWord::Unheard`]). A removal may be among
    /// those events, and a registration under its address behind it. The
    /// worker that stands there is then not the one the prompts were sent
    /// to, and no event that was heard tells the two apart. The registry's
    /// word keeps no address. The trees fill again from the requests that
    /// follow.
    ///
    /// The trees are emptied by the size pass's own call, at no size, of
    /// one name on a token tree and on a string tree
    /// ([`TokenTree::evict_tenant_by_size`]). That call makes one pass,
    /// where a purge by name makes up to three for each address. The call
    /// takes one leaf out at a time and debits it from its worker. A prompt
    /// a request writes meanwhile is never left uncounted. It stays, with
    /// the prompt it extends, as it was sent to the worker that stands. Or
    /// it leaves with its count kept, where the pass takes it between its
    /// attach and its count. The call ends where the tree's total reads
    /// zero. Every address stays listed at no tokens, but one a removal
    /// named: that one is purged by name behind the pass.
    ///
    /// A placement map loses a named address by the store's own removal
    /// ([`ModelPlacements::remove_worker`]). Where events went unheard it
    /// loses every holder touched before the purge's instant, by the
    /// sweep's own rule at no lifetime. A holder a decision touches at
    /// that instant or behind it stays, as one of the registry the purge
    /// stands behind.
    fn forget_the_removed(&self, left: &Left) {
        if let Some(events) = left.unheard() {
            self.host.says(TreeWord::Unheard { events });
        }
        // The stores are copied out and the lock is let go ahead of the
        // purge: a purge makes up to three passes over a tree for every
        // worker that left, and a decision that builds a model's table asks
        // for its tree under this lock.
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
        // The placement maps by the same two calls. A map is emptied by
        // the sweep's own call at no lifetime: every holder written before
        // this instant leaves, one a request writes meanwhile stays, and
        // each model's gauge is set.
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
    /// Notes `event`: a removal names the address that left. A
    /// registration, a replacement and a status change take no worker
    /// away. A worker replaced at its address keeps what the trees and
    /// maps hold for it, for a model it no longer serves too. The classic
    /// policy purges at a removal alone, by its registry's own step.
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

    /// Whether the events ask for a purge: a removal was heard, or events
    /// went unheard.
    fn asks_for_a_purge(&self) -> bool {
        self.unheard > 0 || !self.addresses.is_empty()
    }

    /// The purge of one tree, of either kind, or of one store of placement
    /// maps. `empty` is the tree's size pass at no size or the maps' sweep
    /// at no lifetime, and `forget` the purge of one worker by name.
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
    /// The cell of the lent trees and placement maps. It is filled where a
    /// document put in force first reads sent prefixes: at the start, or
    /// behind a worker's label. The engine asks where it builds a model's
    /// table, so what is lent behind a label is read at the table's next
    /// build.
    trees: Arc<OnceLock<Arc<LentTrees<H>>>>,
}

impl<E, H> EngineCaches<E, H> {
    /// The one object over `events` and the cell `trees`. `later` says
    /// that a later document can fill the cell: the host holds a maker of
    /// later specs, or a controller can push it one. `None` where the
    /// process keeps no indexes of cache events, the cell holds no trees
    /// and no later document can fill it: the engine is then handed
    /// nothing.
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

    fn external_cache(&self, model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
        CacheIndexes::external_cache(self.events.as_deref()?, model)
    }

    /// The tree of the prompts sent to the workers that serve the model at
    /// the phase. For a single request it is the model's tree, and for each
    /// side of a pair a tree of the side's own. A side's tree holds the
    /// prompts sent to the model's prefills or to its decodes. The three
    /// are apart: no side reads the single requests' tree or the other
    /// side's. The encode phase is lent none.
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

    /// The placement map of a single request's model. The engine asks for
    /// it under a hash index alone, at the single phase alone: a pair's
    /// sides are lent none.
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
