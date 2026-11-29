//! The trees a gateway lends Grand Central: a model's token tree, and
//! its string tree for the prompts sent as text.
//!
//! Where Grand Central places every request no classic policy object is
//! made, so no policy keeps the trees of the prompts this process sent. An
//! owner of them stands in a policy's place ([`LentTrees`]). It is made
//! where a document put in force first reads the prefixes sent to each
//! worker: at the engine's start, or behind a worker's `policy` label.
//!
//! The owner keeps the trees in the store type the classic policy keeps its
//! own in, under the numbers of the document in force. Its block size is a
//! token tree's page, and a model's `index` entry states the size its trees
//! are held to and how often. The one size holds a token tree in tokens and
//! a string tree in its own unit: its chars and a weight for each node a
//! worker stands on. The classic policy's one setting does the same, and
//! the classic policy's own pass holds a tree to it.
//!
//! A worker the registry lost is taken out of the trees by the owner's own
//! task, which follows the registry's events
//! ([`LentTrees::follow_removals`]). The registry sends one for every
//! removal. So a worker a mesh peer's word took away leaves the trees as
//! one this process removed does. The engine calls a tree's match and
//! nothing else.
//!
//! A model whose `index` entry is a hash index is lent a placement map in
//! its trees' place ([`LentTrees::placement_map`]), in the store type the
//! classic policy keeps its own in. The entry states how long a holder
//! lives in it and how often it is swept, and the classic policy's own
//! sweep bounds it and counts its gauge. A worker the registry lost leaves
//! the maps by the same task. The engine reads a head's live holders and
//! writes the worker it picked, and nothing else.
//!
//! The engine is handed one object for what this process knows of its
//! workers' caches ([`EngineCaches`]): the cache-event monitor's indexes,
//! these trees and these maps, each to a single request's decision alone.

use std::{
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use kv_index::{
    ModelPlacements, ModelTrees, PlacementMap, TenantId, TokenTree, Tree as StringTree,
};
use parking_lot::{MappedMutexGuard, Mutex, MutexGuard};
use smg_grand_central::{
    document::{IndexKind, IndexSpec, PolicySpec},
    engine::{CacheIndex, CacheIndexes, Phase},
};
use smg_worker::registry::event::WorkerEvent;
use tokio::{
    runtime::Handle,
    sync::broadcast::error::{RecvError, TryRecvError},
};
use tracing::{debug, error, warn};

use super::{
    cache_aware::{evict_trees, CacheAwarePolicy},
    kv_index::event_monitor::KvEventMonitor,
    normalize_model_key,
    utils::PeriodicTask,
};
use crate::routers::common::snapshot::WorkerRegistry;

/// The owner of the trees Grand Central is lent: a token tree and a
/// string tree a model, and a placement map for a model under a hash index.
#[derive(Debug)]
pub(crate) struct LentTrees {
    /// The document the engine runs: a model's `index` entry sizes its
    /// trees and times its placement map ([`PolicySpec::index_for`]). A
    /// document a worker's label puts in force takes its place
    /// ([`Self::follow`]).
    document: Mutex<PolicySpec>,
    /// A token tree's page in tokens: the block size of the document the
    /// owner was made under. Every later document that reads the trees
    /// states the same size, so the page never moves. The settings'
    /// builder holds one block size for the sides of a document, a
    /// label's among them, and refuses a label that names another.
    page: usize,
    /// One store for each size and cadence the models asked so far take.
    stores: Mutex<Vec<SizedTrees>>,
    /// One store of placement maps for each lifetime and cadence the
    /// models asked so far take.
    placements: Mutex<Vec<TimedPlacements>>,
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
    /// by the classic policy's sweep every `sweep_s` seconds: a holder past
    /// its lifetime and a key left with none are dropped, and each model's
    /// gauge is set. The document's longest cadence spawns no sweep, as it
    /// spawns no size pass: a read still passes a holder past its lifetime
    /// and a write drops it, so such a map answers the same and is bounded
    /// by nothing. The routing settings write that cadence for an interval
    /// of zero, and an interval of that many seconds reads the same: the
    /// classic policy starts a timer there, of over 136 years, and this
    /// store starts none.
    fn new(ttl_s: u32, sweep_s: u32) -> Self {
        let maps = Arc::new(ModelPlacements::new());
        let sweep = (sweep_s != u32::MAX).then(|| {
            let maps = Arc::clone(&maps);
            let ttl = Duration::from_secs(u64::from(ttl_s));
            PeriodicTask::spawn(u64::from(sweep_s), "PlacementSweep", move || {
                CacheAwarePolicy::sweep_placement_index(&maps, ttl, Instant::now());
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

/// The trees of the models whose `index` entries state one size and one
/// cadence, with the pass that holds them to it.
#[derive(Debug)]
struct SizedTrees {
    max_size: u64,
    sweep_s: u32,
    trees: Arc<ModelTrees>,
    /// Whether the line of a size no pass holds is still owed: the store's
    /// first token tree takes it ([`LentTrees::token_tree`]).
    unsaid: bool,
    /// The size pass on its timer. It ends with the owner.
    _size_pass: Option<PeriodicTask>,
}

impl SizedTrees {
    /// A store of trees, a token tree of `page` tokens a page, each held to
    /// `max_size` by the classic policy's pass every `sweep_s` seconds: a
    /// token tree to that many tokens, a string tree to that size in its
    /// own unit (its chars and a weight for each node). The document's
    /// longest cadence spawns no pass: the routing settings' interval of
    /// zero is written as that cadence, and the classic policy runs no pass
    /// at that interval. A store with no pass holds its trees to no size,
    /// whatever `max_size` reads.
    fn new(page: usize, max_size: u64, sweep_s: u32) -> Self {
        let trees = Arc::new(ModelTrees::new(page));
        let size_pass = (sweep_s != u32::MAX).then(|| {
            let trees = Arc::clone(&trees);
            let max_size = usize::try_from(max_size).unwrap_or(usize::MAX);
            PeriodicTask::spawn(u64::from(sweep_s), "Eviction", move || {
                evict_trees(&trees, max_size);
            })
        });
        Self {
            max_size,
            sweep_s,
            trees,
            unsaid: size_pass.is_none() && max_size != u64::MAX,
            _size_pass: size_pass,
        }
    }
}

impl LentTrees {
    /// The owner under the numbers of `document`, the document the engine
    /// runs, whose block size is `page` tokens. The document the routing
    /// settings mean states the settings' own numbers, so the trees take
    /// them as the classic policy's do. A supplied document states its own.
    pub(crate) fn of_document(document: PolicySpec, page: u32) -> Self {
        Self {
            document: Mutex::new(document),
            page: usize::try_from(page).unwrap_or(usize::MAX),
            stores: Mutex::new(Vec::new()),
            placements: Mutex::new(Vec::new()),
        }
    }

    /// The owner in `cell`. The first call makes it under the numbers of
    /// `document`, whose block size is `page` tokens. Every later call is
    /// handed that owner, whatever it names.
    ///
    /// The owner is made with the task that takes a worker `workers` lost
    /// out of the trees ([`Self::follow_removals`]), on the runtime the
    /// call is made on. The engine's start runs on one, and so does a
    /// registration. Where none is entered no task is started, nothing
    /// takes a worker out of the trees or the placement maps, and a debug
    /// line says so.
    pub(crate) fn lend(
        cell: &OnceLock<Arc<Self>>,
        document: &PolicySpec,
        page: u32,
        workers: &WorkerRegistry,
    ) -> Arc<Self> {
        let made = || {
            let trees = Arc::new(Self::of_document(document.clone(), page));
            match Handle::try_current() {
                Ok(runtime) => trees.follow_removals(workers, &runtime),
                Err(_) => debug!("No runtime is entered: no task takes a worker that leaves out of the lent trees and placement maps"),
            }
            trees
        };
        Arc::clone(cell.get_or_init(made))
    }

    /// Puts the trees of `cell` under `document`, a document a worker's
    /// label is about to put in force. An owner that stands follows it
    /// ([`Self::follow`]), and the document it followed before is answered
    /// for a caller whose apply is refused. Where none stands and the
    /// document reads the prefixes sent to each worker (`reads`), the owner
    /// is made under it ([`Self::lend`]). The first document in force to
    /// read them is then a label's. A document that reads none makes no
    /// owner.
    pub(crate) fn under(
        cell: &OnceLock<Arc<Self>>,
        document: PolicySpec,
        reads: bool,
        page: u32,
        workers: &WorkerRegistry,
    ) -> Option<PolicySpec> {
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
    /// and still sets the model's gauge by it, beside the new store's: the
    /// gauge then reads the store swept last. Every document of a process
    /// is made from its one configuration, whose sides share one index
    /// entry: the settings time a model one way for its life.
    pub(crate) fn follow(&self, document: PolicySpec) -> PolicySpec {
        std::mem::replace(&mut *self.document.lock(), document)
    }

    /// The number of the document the trees are sized by: for a case that
    /// reads which spec they follow.
    #[cfg(test)]
    pub(crate) fn follows(&self) -> u64 {
        self.document.lock().generation
    }

    /// The `index` entry of `model` in the document in force at the ask
    /// ([`Self::follow`]), or the entry's defaults where that document
    /// writes none for it. The document's lock is let go at the return,
    /// ahead of a store's: no caller holds the two.
    fn entry_of(&self, model: &str) -> IndexSpec {
        let document = self.document.lock();
        let entry = document.index_for(model);
        entry.map_or_else(IndexSpec::default, |(_, entry)| entry.clone())
    }

    /// The placement map of `model`, made at its first ask: every later ask
    /// under the same `index` entry is handed the same map. It stands with
    /// the maps of its lifetime and its cadence, a store made at the first
    /// ask for a map of that lifetime and cadence ([`Self::entry_of`]). The
    /// engine asks when it builds a model's table under a hash index, not
    /// for a request.
    ///
    /// The first map of a store that starts no sweep
    /// ([`TimedPlacements::new`]) is lent with one line at warn that says
    /// so. The line names the `index` entries of the hash kind that state
    /// that lifetime and that cadence in this owner's document. The
    /// document is read twice: for the model's entry, which times the
    /// map, and once the store is made, for the line's names. The engine
    /// asks under an entry of the hash kind in the document it decides
    /// by. Another may be in force here at either read
    /// ([`Self::follow`]): the map is then timed by an entry of either
    /// kind, and the line names the hash entries of the document its own
    /// read finds. It can name none.
    pub(crate) fn placement_map(&self, model: &str) -> Arc<PlacementMap> {
        let IndexSpec { ttl_s, sweep_s, .. } = self.entry_of(model);
        let mut stores = self.placements.lock();
        let found = stores
            .iter()
            .position(|store| store.ttl_s == ttl_s && store.sweep_s == sweep_s);
        let at = found.unwrap_or_else(|| {
            stores.push(TimedPlacements::new(ttl_s, sweep_s));
            stores.len() - 1
        });
        let map = stores[at].maps.get_or_new(normalize_model_key(model));
        // A store made here with no sweep owes its line.
        let unswept = found.is_none() && stores[at]._sweep.is_none();
        // The line is written with the lock let go, and the document is
        // read behind the drop of the stores: no caller holds the two
        // locks.
        drop(stores);
        if unswept {
            let index: Vec<String> = self
                .document
                .lock()
                .index
                .iter()
                .filter(|(_, entry)| {
                    entry.kind == IndexKind::Hash
                        && entry.ttl_s == ttl_s
                        && entry.sweep_s == sweep_s
                })
                .map(|(key, _)| key.clone())
                .collect();
            warn!(
                ?index,
                ttl_s,
                sweep_s,
                "No periodic sweep starts for the lent placement maps of this ttl_s and sweep_s: this sweep_s is the longest cadence, at which none starts, so no timer drops a key whose holders are past their lifetime"
            );
        }
        map
    }

    /// The token tree of `model`, made at its first ask: every later ask
    /// under the same `index` entry is handed the same tree. It stands with
    /// the trees of its size and its cadence ([`Self::store_of`]). The
    /// engine asks when it builds a model's table, not for a request.
    ///
    /// The first token tree of a size under the largest that no pass holds
    /// ([`SizedTrees::new`]) is lent with one line at warn that says so and
    /// names the `index` entries of the tree kind that state that size and
    /// that cadence in the document in force when the line is written:
    /// under an entry of the hash kind no tree is asked for.
    pub(crate) fn token_tree(&self, model: &str) -> Arc<TokenTree> {
        let mut store = self.store_of(model);
        let (max_size, sweep_s) = (store.max_size, store.sweep_s);
        // The store's first token tree takes the line the store owes.
        let unheld = std::mem::take(&mut store.unsaid);
        let trees = Arc::clone(&store.trees);
        // The tree is looked up and the line is written with the lock let
        // go: a decision that builds a model's table asks for its tree
        // under it.
        drop(store);
        let tree = trees.token_tree_or_new(normalize_model_key(model));
        if unheld {
            // Entries of one size and one cadence share the store, and a
            // tree is asked for under the tree kind alone: an entry of the
            // hash kind is not named. The document is read behind the drop
            // of the store: no caller holds the two locks.
            let index: Vec<String> = self
                .document
                .lock()
                .index
                .iter()
                .filter(|(_, entry)| {
                    entry.kind == IndexKind::Tree
                        && entry.max_size == max_size
                        && entry.sweep_s == sweep_s
                })
                .map(|(key, _)| key.clone())
                .collect();
            warn!(
                ?index,
                max_size,
                sweep_s,
                "The lent token trees of this max_size are held to no size: this sweep_s is the longest cadence, at which no size pass starts"
            );
        }
        tree
    }

    /// The string tree of `model`, for the prompts sent as text: made at
    /// its first ask, handed again at every later one, and kept in the
    /// store that keeps the model's token tree. The engine asks when it
    /// builds a model's table, whatever the model's index holds.
    pub(crate) fn string_tree(&self, model: &str) -> Arc<StringTree> {
        let trees = Arc::clone(&self.store_of(model).trees);
        trees.string_tree_or_new(normalize_model_key(model))
    }

    /// The store of the trees of `model`'s size and cadence, made at the
    /// first ask for a tree of that size and cadence. The two are the
    /// model's `index` entry of the document in force at the ask
    /// ([`Self::entry_of`]). It is handed under the lock of the stores: a
    /// caller takes what it reads of the store and lets the lock go before
    /// it looks a tree up.
    fn store_of(&self, model: &str) -> MappedMutexGuard<'_, SizedTrees> {
        let IndexSpec {
            max_size, sweep_s, ..
        } = self.entry_of(model);
        let mut stores = self.stores.lock();
        let found = stores
            .iter()
            .position(|store| store.max_size == max_size && store.sweep_s == sweep_s);
        let at = found.unwrap_or_else(|| {
            stores.push(SizedTrees::new(self.page, max_size, sweep_s));
            stores.len() - 1
        });
        MutexGuard::map(stores, |stores| &mut stores[at])
    }

    /// Starts the task that takes a worker the registry lost out of the
    /// trees, on `runtime`. It wakes on the registry's events, and at a
    /// removal it purges ([`Self::forget_the_removed`]). The registry sends
    /// the event for every removal, whichever way the worker left: a
    /// removal of this process's, or a mesh peer's word, which runs no step
    /// of a removal here. The events that wait together are one purge.
    /// Events the task did not hear may hold a removal, so they are one
    /// too, of every address. A registration, a replacement and a status
    /// change purge nothing. A purge walks a tree for each worker that
    /// left, so it runs off the runtime's own threads, and the task reads
    /// no event until it ends.
    ///
    /// The task holds the trees weakly, and of the registry its events
    /// alone. It ends with the registry, at the first event after the
    /// trees are gone, or with its runtime.
    pub(crate) fn follow_removals(self: &Arc<Self>, registry: &WorkerRegistry, runtime: &Handle) {
        let mut events = registry.subscribe_events();
        let trees = Arc::downgrade(self);
        runtime.spawn(async move {
            loop {
                let mut left = Left::default();
                match events.recv().await {
                    Ok(event) => left.note(&event),
                    Err(RecvError::Lagged(lost)) => left.unheard += lost,
                    Err(RecvError::Closed) => return,
                }
                loop {
                    match events.try_recv() {
                        Ok(event) => left.note(&event),
                        Err(TryRecvError::Lagged(lost)) => left.unheard += lost,
                        Err(TryRecvError::Empty | TryRecvError::Closed) => break,
                    }
                }
                let Some(trees) = trees.upgrade() else {
                    return;
                };
                if !left.asks_for_a_purge() {
                    continue;
                }
                let purge = tokio::task::spawn_blocking(move || trees.forget_the_removed(&left));
                // A purge that panicked is this task's last: the size pass
                // alone bounds the trees from here on, and a map keeps a
                // worker that left until its holder's lifetime ends.
                if let Err(ended) = purge.await {
                    if ended.is_panic() {
                        error!("A purge of the lent trees and placement maps panicked: no worker that leaves is taken out of them from here on");
                    }
                    return;
                }
            }
        });
    }

    /// Takes the workers `left` says left out of every tree and every
    /// placement map. No decision made behind its leaving writes a worker
    /// again, so the size pass alone would keep its prompts for good, and
    /// a map would name it a holder until its lifetime ends. A decision
    /// under way at the leaving can still write the worker behind the
    /// purge, as the classic policy's can (`select_worker_hash` writes
    /// behind its pick, and `remove_worker_by_url` purges beside it). A map
    /// passes such a holder while no worker stands at its address, and
    /// names it for a worker registered there again inside the holder's
    /// lifetime. Past that lifetime the key's next read, write or sweep
    /// drops it.
    ///
    /// An address a removal named leaves, and nobody is asked: it leaves
    /// whether or not a worker is registered under it again by now. The
    /// purge runs behind the removal's event. A worker registered at the
    /// address again is named by the old entries until the purge has run,
    /// and behind it by none but one such a decision wrote: its cache may
    /// not have outlived the worker that left.
    ///
    /// Where events went unheard, every prompt leaves every tree, and a
    /// line at warn says so. A removal may be among those events, and a
    /// registration under its address behind it. The worker that stands
    /// there is then not the one the prompts were sent to, and no event
    /// that was heard tells the two apart: the registry's word keeps no
    /// address. The trees fill again from the requests that follow.
    ///
    /// The trees are emptied by the size pass's own call, at no size, of
    /// one name on a token tree and on a string tree
    /// ([`TokenTree::evict_tenant_by_size`]): one pass, where a purge by
    /// name makes up to three for each address. The call takes one leaf
    /// out at a time and debits it from its worker. A prompt a request
    /// writes meanwhile is never left uncounted. It stays, with the prompt
    /// it extends, as it was sent to the worker that stands. Or it leaves
    /// with its count kept, where the pass takes it between its attach
    /// and its count. The call ends where the tree's total reads zero.
    /// Every address stays listed at no tokens, but one a removal named:
    /// that one is purged by name behind the pass.
    ///
    /// A placement map loses a named address by the store's own removal
    /// ([`ModelPlacements::remove_worker`]). Where events went unheard it
    /// loses every holder touched before the purge's instant, by the
    /// sweep's own rule at no lifetime: a holder a decision touches at
    /// that instant or behind it stays, as one of the registry the purge
    /// stands behind.
    fn forget_the_removed(&self, left: &Left) {
        if left.unheard > 0 {
            warn!(
                "{} events of the worker registry went unheard: the lent trees are emptied and the placement maps lose every holder touched before this purge, and cache_aware fills them again from the requests that follow",
                left.unheard
            );
        }
        // The stores are copied out and the lock is let go ahead of the
        // purge: a purge makes up to three passes over a tree for every
        // worker that left, and a decision that builds a model's table asks
        // for its tree under this lock.
        let stores: Vec<Arc<ModelTrees>> = self
            .stores
            .lock()
            .iter()
            .map(|store| Arc::clone(&store.trees))
            .collect();
        for tree in stores.iter().flat_map(|trees| trees.token_trees()) {
            left.purge(
                || tree.evict_tenant_by_size(0),
                |worker| tree.remove_tenant_all(worker),
            );
        }
        for tree in stores.iter().flat_map(|trees| trees.string_trees()) {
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
                    CacheAwarePolicy::sweep_placement_index(maps, Duration::ZERO, Instant::now());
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
    /// maps hold for it, for a model it no longer serves too: the classic
    /// policy purges at a removal alone (`RemoveFromPolicyRegistryStep`).
    fn note(&mut self, event: &WorkerEvent) {
        if let WorkerEvent::Removed { worker, .. } = event {
            self.addresses.push(worker.url().to_owned());
        }
    }

    /// Whether the events ask for a purge: a removal was heard, or events
    /// went unheard.
    fn asks_for_a_purge(&self) -> bool {
        self.unheard > 0 || !self.addresses.is_empty()
    }

    /// The purge of one tree, of either kind, or of one store of placement
    /// maps: `empty` is the tree's size pass at no size or the maps' sweep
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

/// What a gateway answers Grand Central of its workers' caches, as one
/// object: the indexes of the cache-event monitor, and the trees and
/// placement maps it lends.
pub(crate) struct EngineCaches {
    /// The cache-event monitor, where the process keeps one.
    events: Option<Arc<KvEventMonitor>>,
    /// The cell of the lent trees and placement maps. It is filled where a
    /// document put in force first reads sent prefixes: at the start, or
    /// behind a worker's label. The engine asks where it builds a model's
    /// table, so what is lent behind a label is read at the table's next
    /// build.
    trees: Arc<OnceLock<Arc<LentTrees>>>,
}

impl EngineCaches {
    /// The one object over `events` and the cell `trees`. `later` says
    /// that a later document can fill the cell: the registry holds a maker
    /// of later specs. `None` where the process keeps no monitor, the cell
    /// holds no trees and no later document can fill it: the engine is then
    /// handed nothing.
    pub(crate) fn of(
        events: Option<Arc<KvEventMonitor>>,
        trees: Arc<OnceLock<Arc<LentTrees>>>,
        later: bool,
    ) -> Option<Self> {
        (events.is_some() || trees.get().is_some() || later).then_some(Self { events, trees })
    }
}

impl CacheIndexes for EngineCaches {
    fn index(&self, model: &str) -> Option<Arc<dyn CacheIndex>> {
        CacheIndexes::index(self.events.as_deref()?, model)
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        CacheIndexes::block_size(self.events.as_deref()?, model)
    }

    /// The tree of a single request's model. A pair's sides are lent none:
    /// the engine reads no tree for a prefill or a decode side yet.
    fn token_tree(&self, model: &str, phase: Phase) -> Option<Arc<TokenTree>> {
        match phase {
            Phase::Single => Some(self.trees.get()?.token_tree(model)),
            Phase::Prefill | Phase::Decode | Phase::Encode => None,
        }
    }

    /// The string tree of a single request's model, for a request this
    /// gateway holds as text. A pair's sides are lent none, as they are
    /// lent no token tree.
    fn string_tree(&self, model: &str, phase: Phase) -> Option<Arc<StringTree>> {
        match phase {
            Phase::Single => Some(self.trees.get()?.string_tree(model)),
            Phase::Prefill | Phase::Decode | Phase::Encode => None,
        }
    }

    /// The placement map of a single request's model. The engine asks for
    /// it under a hash index alone. A pair's sides are lent none, as they
    /// are lent no tree.
    fn placement_map(&self, model: &str, phase: Phase) -> Option<Arc<PlacementMap>> {
        match phase {
            Phase::Single => Some(self.trees.get()?.placement_map(model)),
            Phase::Prefill | Phase::Decode | Phase::Encode => None,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/lent_trees/tests.rs"]
mod tests;
