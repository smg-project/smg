//! The cell a program keeps beside each worker list it publishes, and the
//! engine's value of the list in it.
//!
//! A program that decides in its own process keeps its workers in the lists
//! its registry publishes. The engine keeps one value of each list
//! ([`PoolMembers`]), in a cell the program lends with the list:
//!
//! - [`ListCell`] is the cell, empty when its list is published.
//! - [`LentList`] is a list lent with its cell and its workers' facts.
//! - [`PublishedList`] is a list with its cell and its facts in one value.
//! - [`wire_number`] is the number such a program may state for a worker's
//!   runtime and transport among those facts.
//! - [`ModelLists`] is the program's side: for a model, each list published
//!   so far, lent so ([`InProcess::set_lists`]).
//! - [`InProcess::members_of`] is the engine's read of a lent list: the
//!   value the cell holds under the document in force, made first where
//!   it holds none.
//!
//! The engine keeps no list and no value of one. A value made here lives in
//! its cell, and falls with the list that the cell stands beside.

use std::{
    fmt,
    sync::{Arc, OnceLock},
};

#[cfg(feature = "follower")]
use rustc_hash::{FxBuildHasher, FxHashMap};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    runtime::PoolRoutingSummary,
};
use tracing::warn;

use super::{InProcess, PoolMembers};
use crate::engine::view::FixedFacts;

/// A worker list's cache, empty when the list is published.
///
/// - One value per applied spec under which any engine reads the list. Values stay in place for
///   ongoing decisions while the list lives.
/// - After [`InProcess::apply`], a host must publish each worker list again with a fresh cell (as
///   the gateway and controller do via `WorkerRegistry::publish_again`).
///   Without republishing, each apply appends another value to the cell's chain that stays
///   allocated and walked past until the list is published again.
/// - The first read per spec pays for a fill that grows with the list. [`InProcess::set_lists`]
///   can move it off the request path. Later reads compare spec numbers up to the match.
/// - With `follower`, the third field maps worker object addresses to first positions.
///   Built on first lookup only for lists over 21 workers, it uses under 40 bytes per worker.
#[derive(Default)]
pub struct ListCell(
    /// Boxed: a value is aligned to cache lines of its own for the word a
    /// pick writes, which would otherwise pad every list's cell.
    OnceLock<Box<Made>>,
    /// The routing summary the host built with the list ([`Self::with_summary`]). Only the
    /// cell a list is published with carries one; the cells of later values hold none.
    Option<Arc<PoolRoutingSummary>>,
    #[cfg(feature = "follower")] OnceLock<Box<Places>>,
);

impl fmt::Debug for ListCell {
    /// How many values the cell holds and the number of the document each
    /// was made under, in the order they were made. No worker's record is
    /// printed: a program's value of a generation is formatted with its
    /// cells, and a cell's values hold every record of its list.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut under = Vec::new();
        let mut cell = self;
        while let Some(made) = cell.0.get() {
            under.push(made.under);
            cell = &made.next;
        }
        let mut shown = f.debug_struct("ListCell");
        shown.field("values", &under.len()).field("under", &under);
        shown.finish()
    }
}

impl Drop for ListCell {
    /// The cell's values fall one behind the other, and not each inside the
    /// fall of the one made before it. A cell holds as many values as
    /// documents asked its list, and their fall takes no deeper a stack.
    fn drop(&mut self) {
        let mut next = self.0.take();
        while let Some(mut made) = next {
            next = made.next.0.take();
        }
    }
}

impl ListCell {
    /// An empty cell carrying a pre-built routing summary for its list.
    /// Reads no worker and takes no lock. The engine reads `summary` in place
    /// of asking each worker of the list ([`PublishedList::with_summary`]), so
    /// it must be the summary of that list's workers.
    #[must_use]
    pub fn with_summary(summary: Option<Arc<PoolRoutingSummary>>) -> Self {
        Self(
            OnceLock::new(),
            summary,
            #[cfg(feature = "follower")]
            OnceLock::new(),
        )
    }

    /// The pre-built routing summary attached to this cell, if any.
    #[inline]
    #[must_use]
    pub fn summary(&self) -> Option<&Arc<PoolRoutingSummary>> {
        self.1.as_ref()
    }

    /// The value the cell took first, where that value was made under the
    /// document `number`: one read of the cell and one compare, in the
    /// caller's own code.
    #[inline]
    pub(super) fn first_under(&self, number: u64) -> Option<&PoolMembers> {
        match self.0.get() {
            Some(made) if made.under == number => Some(&made.members),
            _ => None,
        }
    }

    /// The value under the document `number`, found along the cell's chain,
    /// or made by `make` into the chain's first empty cell. Several may
    /// come here at once for one empty cell: one of them makes the value
    /// and the others wait for it. `workers` is the list the cell is lent
    /// with: a build with debug assertions holds each value the walk
    /// passes to it.
    pub(super) fn found_or_made<'a>(
        &'a self,
        number: u64,
        base: u64,
        workers: &Arc<[Arc<dyn Worker>]>,
        make: impl Fn() -> PoolMembers,
    ) -> &'a PoolMembers {
        let mut cell = self;
        let mut older = 0usize;
        let mut warned = false;
        loop {
            let mut filled = false;
            let warn = !warned && older >= CHAIN_WARN_DEPTH;
            let made = cell.0.get_or_init(|| {
                filled = true;
                Box::new(Made {
                    under: number,
                    warned: warn,
                    members: make(),
                    next: Self::default(),
                })
            });
            if filled && warn {
                warn_chain_growth(older);
            }
            if made.under == number {
                return &made.members;
            }
            // A value made under another document is of the same list:
            // asked of each one the walk passes, so a cell lent with
            // another list is refused whichever engine asks it.
            debug_assert!(
                Arc::ptr_eq(made.members.workers(), workers),
                "a cell is lent with the list it stands beside"
            );
            warned |= made.warned;
            if made.under < base {
                older += 1;
            }
            cell = &made.next;
        }
    }
}

/// Earlier-document value threshold at which a cell warns once about chain growth.
const CHAIN_WARN_DEPTH: usize = 16;

#[cold]
#[inline(never)]
fn warn_chain_growth(older: usize) {
    warn!(
        older,
        "worker list cell chain holds {older} values from earlier documents; \
         if a host reuses lists across InProcess::apply, republish them so lookups stay O(1) and old spec values are freed"
    );
}

#[cfg(feature = "follower")]
impl ListCell {
    /// The first place of `worker` in `workers`, the list the cell is lent
    /// with, as a walk of the list answers it. `None` for a worker the
    /// list does not hold. A list of [`WALKED`] workers or fewer is walked,
    /// in the caller's own code. A longer one is looked up in its places
    /// ([`Self::looked_up`]).
    #[inline]
    pub(super) fn place_of(
        &self,
        workers: &Arc<[Arc<dyn Worker>]>,
        worker: &Arc<dyn Worker>,
    ) -> Option<usize> {
        if workers.len() > WALKED {
            return self.looked_up(workers, worker);
        }
        workers.iter().position(|held| Arc::ptr_eq(held, worker))
    }

    /// [`Self::place_of`] for longer lists. The first lookup builds [`Places`] once while
    /// concurrent lookups wait. A debug assertion checks that the map belongs to `workers`.
    /// Kept out of line so only the walk for short lists is inlined.
    #[inline(never)]
    fn looked_up(
        &self,
        workers: &Arc<[Arc<dyn Worker>]>,
        worker: &Arc<dyn Worker>,
    ) -> Option<usize> {
        let places = self.2.get_or_init(|| Box::new(Places::of(workers)));
        debug_assert!(
            places.are_of(workers),
            "a cell is lent with the list it stands beside"
        );
        places.place_of(workers, worker)
    }
}

/// One value of a list in its cell: the engine's value, the number of the
/// applied document it was made under, and the cell of the value made
/// behind it.
struct Made {
    under: u64,
    warned: bool,
    members: PoolMembers,
    next: ListCell,
}

/// A list this long or shorter is walked for a worker's place and gets no
/// places: a lookup costs what a walk of this many workers costs.
#[cfg(feature = "follower")]
pub(super) const WALKED: usize = 21;

/// The places of a list's workers by the addresses of their objects, and
/// the list they are of: what a cell holds beside the engine's values.
#[cfg(feature = "follower")]
struct Places {
    /// The list the places were made of: the one the cell stands beside.
    list: Arc<[Arc<dyn Worker>]>,
    /// Each object's first place in the list, by the object's address.
    by_address: FxHashMap<usize, usize>,
}

#[cfg(feature = "follower")]
impl Places {
    /// The places of `workers`: one pass over the list in its order, so an
    /// object that stands at two places keeps its first.
    fn of(workers: &Arc<[Arc<dyn Worker>]>) -> Self {
        let mut by_address = FxHashMap::with_capacity_and_hasher(workers.len(), FxBuildHasher);
        for (place, worker) in workers.iter().enumerate() {
            by_address.entry(address(worker)).or_insert(place);
        }
        Self {
            list: Arc::clone(workers),
            by_address,
        }
    }

    /// Whether the places were made of `workers`: of that very list, by its
    /// address. A cell asks it of the list it is lent with, in a build with
    /// debug assertions.
    fn are_of(&self, workers: &Arc<[Arc<dyn Worker>]>) -> bool {
        Arc::ptr_eq(&self.list, workers)
    }

    /// The first place of `worker` in `workers`. The list is asked itself at
    /// the place found, in every build: a place is answered only where
    /// `workers` holds that very object there. So places made of another
    /// list answer no wrong place, whatever they hold.
    fn place_of(&self, workers: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>) -> Option<usize> {
        let &place = self.by_address.get(&address(worker))?;
        Arc::ptr_eq(workers.get(place)?, worker).then_some(place)
    }
}

/// The address of a worker's object: what [`Arc::ptr_eq`] compares.
#[cfg(feature = "follower")]
fn address(worker: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(worker).cast::<()>().addr()
}

/// A worker list lent with its cell and its facts. The list is a shared
/// one the program's registry published, or one the program derived from
/// it.
///
/// The cell is the one beside `workers` and is lent with no other list: the
/// value in it is of the list that filled it.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct LentList<'a> {
    /// The list, as the program published it.
    pub workers: &'a Arc<[Arc<dyn Worker>]>,
    /// The cell the program keeps beside the list.
    pub cell: &'a ListCell,
    /// One [`FixedFacts`] per worker in list order, read only at the fill; `None`: all default.
    ///
    /// # Panics
    ///
    /// - A count mismatch panics on every fill attempt in every build. No new value is cached.
    /// - Set [`FixedFacts::id`] for all workers across all lists or none, with no repeats per
    ///   list. Debug assertions catch partial or duplicate ids only within the list being filled.
    /// - [`InProcess::pick`] and a pair's or an encode request's own `decide` pass the panic to
    ///   their caller; the engine's entries answer `DecisionRefused::Faulted` and count it.
    /// - The engine's task holds and counts it ([`InProcess::upkeep_faults`]).
    pub facts: Option<&'a [FixedFacts]>,
}

impl<'a> LentList<'a> {
    /// A list and the cell its program keeps beside it, with no facts of its
    /// workers: every worker then states the default ([`Self::facts`]). A
    /// program that knows its workers assigns them. It checks nothing. Code
    /// outside this crate starts here: the record gains fields, so no literal
    /// of it builds there.
    #[inline]
    #[must_use]
    pub const fn of(workers: &'a Arc<[Arc<dyn Worker>]>, cell: &'a ListCell) -> Self {
        Self {
            workers,
            cell,
            facts: None,
        }
    }

    /// The pre-built routing summary carried by this list's cell, if any.
    #[inline]
    #[must_use]
    pub fn summary(&self) -> Option<&'a Arc<PoolRoutingSummary>> {
        self.cell.summary()
    }
}

/// The number a host may state for a runtime over a transport: one for
/// each pair of the worker crate's two lists, never zero, which states
/// none, and under 16,777,216, where a controller's own numbers begin.
///
/// A host states it of each worker among the facts it lends with a list
/// ([`DemandFacts::runtime`](crate::engine::DemandFacts::runtime)), and as
/// the demand of a request it holds to one runtime and transport
/// ([`Demands::runtime`](crate::engine::Demands::runtime)). The engine
/// compares the two and reads no more of a number, so a host may number
/// its pairs another way. A controller numbers a row by this table, above
/// that bound.
#[inline]
#[must_use]
pub const fn wire_number(runtime: RuntimeType, connection: ConnectionMode) -> u32 {
    // Every runtime and transport by its name and no rest: one added later
    // does not build until it has a number of its own, and no number told
    // moves with the order of the worker crate's lists.
    let runtime = match runtime {
        RuntimeType::Unspecified => 0,
        RuntimeType::Sglang => 1,
        RuntimeType::Vllm => 2,
        RuntimeType::Trtllm => 3,
        RuntimeType::Mlx => 4,
        RuntimeType::TokenSpeed => 5,
        RuntimeType::Generic => 6,
        RuntimeType::External => 7,
    };
    let connection = match connection {
        ConnectionMode::Http => 1,
        ConnectionMode::Grpc => 2,
        ConnectionMode::Zmq => 3,
    };
    // The transport stands in the low byte: one added later takes the next
    // number, and no two pairs share one.
    (runtime << 8) | connection
}

/// A worker list as a program publishes it: the list, its cell and its
/// workers' facts, lent together by [`Self::lent`] so the cell goes out with
/// no other list.
///
/// Publish a fresh [`PublishedList`] after each [`InProcess::apply`] (as the
/// gateway and controller do with `WorkerRegistry::publish_again`). Reusing an
/// old list across applies appends a value to its [`ListCell`] chain per
/// document, leaving older values allocated and walked past until the list is
/// published again.
///
/// [`Self::new`] reads no worker and takes no lock, so it fits under a
/// registry's guard. A list with facts reads its workers, so it is built
/// outside that guard: at the list's first lending, in a once-cell of the
/// program's value.
#[derive(Debug)]
pub struct PublishedList {
    workers: Arc<[Arc<dyn Worker>]>,
    facts: Option<Box<[FixedFacts]>>,
    cell: ListCell,
}

impl PublishedList {
    /// `workers` published with nothing stated of them: each states the
    /// default. Reads no worker and takes no lock.
    #[must_use]
    pub fn new(workers: Arc<[Arc<dyn Worker>]>) -> Self {
        Self::with_summary(workers, None)
    }

    /// `workers` published with a pre-built routing summary and default facts.
    /// Reads no worker and takes no lock. The engine reads `summary` in place
    /// of asking each worker whether its published state is available, so it
    /// must be the summary of these workers. With `None` it asks the workers.
    #[must_use]
    pub fn with_summary(
        workers: Arc<[Arc<dyn Worker>]>,
        summary: Option<Arc<PoolRoutingSummary>>,
    ) -> Self {
        debug_assert!(
            summary
                .as_ref()
                .is_none_or(|summary| summary.len() == workers.len()),
            "a list's summary must match its worker count"
        );
        Self {
            workers,
            facts: None,
            cell: ListCell::with_summary(summary),
        }
    }

    /// `workers` published with what `facts_of` states of each: asked once
    /// a worker, in the list's order.
    #[must_use]
    pub fn with_facts(
        workers: Arc<[Arc<dyn Worker>]>,
        facts_of: impl FnMut(&Arc<dyn Worker>) -> FixedFacts,
    ) -> Self {
        let facts = workers.iter().map(facts_of).collect();
        Self::stating(workers, facts)
    }

    /// `workers` published with `facts`, which the program made in a pass
    /// of its own: one a worker, in the list's order.
    ///
    /// # Panics
    ///
    /// Facts of another count than the list are an error of the program,
    /// refused here in every build. A list lent so would be refused at
    /// each ask of it ([`LentList::facts`]).
    #[must_use]
    pub fn stating(workers: Arc<[Arc<dyn Worker>]>, facts: Box<[FixedFacts]>) -> Self {
        Self::stating_with_summary(workers, facts, None)
    }

    /// [`Self::stating`] with a pre-built routing summary for `workers`. The
    /// engine reads `summary` in place of asking each worker, so it must be
    /// the summary of these workers ([`Self::with_summary`]).
    ///
    /// # Panics
    ///
    /// Panics if `facts.len() != workers.len()`.
    #[must_use]
    pub fn stating_with_summary(
        workers: Arc<[Arc<dyn Worker>]>,
        facts: Box<[FixedFacts]>,
        summary: Option<Arc<PoolRoutingSummary>>,
    ) -> Self {
        assert_eq!(
            facts.len(),
            workers.len(),
            "a list is published with one fact a worker"
        );
        debug_assert!(
            summary
                .as_ref()
                .is_none_or(|summary| summary.len() == workers.len()),
            "a list's summary must match its worker count"
        );
        Self {
            workers,
            facts: Some(facts),
            cell: ListCell::with_summary(summary),
        }
    }

    /// The list, lent with its cell and its facts. A request lends each of
    /// its lists once, so this is read in the caller's own code.
    #[inline]
    #[must_use]
    pub fn lent(&self) -> LentList<'_> {
        LentList {
            workers: &self.workers,
            cell: &self.cell,
            facts: self.facts.as_deref(),
        }
    }

    /// The list.
    #[inline]
    #[must_use]
    pub fn workers(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.workers
    }

    /// The pre-built routing summary attached to this list, if any.
    #[inline]
    #[must_use]
    pub fn summary(&self) -> Option<&Arc<PoolRoutingSummary>> {
        self.cell.summary()
    }
}

/// A program's worker lists by model, as the engine is handed them: each
/// list with its cell and with what the program knows of its workers.
///
/// A program implements it over its registry. The lists, their cells and
/// their facts live in the program's own value of a membership generation,
/// and an implementation lends them from there: nothing is copied for the
/// engine.
pub trait ModelLists: fmt::Debug + Send + Sync + 'static {
    /// Lend each published list for `model` to `hand` for one call ([`InProcess::set_lists`]).
    ///
    /// The engine's `hand` never panics. It catches and counts fill panics. If `lists_of` panics,
    /// the task continues, skipping only this model's remaining lists. Stages are still notified.
    ///
    /// # Invariants
    ///
    /// - Include the shared list and all derived lists built so far. Pass none if `model` has
    ///   no workers. A list built later is filled on first use.
    /// - Hold no registry guard while calling `hand`. It reads each worker of a list it fills.
    /// - Do not wait here. Only the engine's task calls this, off the request path. Waiting
    ///   blocks event handling and updates to the load snapshot.
    /// - The task may ask before you record a membership change. If facts depend on that record,
    ///   pass no lists for the model until it is ready. A filled cell keeps those facts.
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>));
}

/// The lists a program handed the engine ([`InProcess::set_lists`]).
#[derive(Debug, Default)]
pub(super) struct HandedLists(OnceLock<Arc<dyn ModelLists>>);

impl HandedLists {
    /// The lists, where the program handed any: the engine's task asks
    /// for a word's models only then.
    pub(super) fn get(&self) -> Option<&Arc<dyn ModelLists>> {
        self.0.get()
    }
}

impl InProcess {
    /// Registers the program's worker lists once. Later calls are ignored.
    ///
    /// Only with a registry ([`Self::set_registry`]) can the task ([`Self::run`]) fill cells
    /// ahead of requests. Within one upkeep of the call it fills the lists [`ModelLists::lists_of`]
    /// supplies for registered workers' models. A full registry read covers all such models.
    /// Registration and removal cover the worker's models. Replacement covers both workers' models.
    ///
    /// A request fills its list if it gets there first. The task can miss a list published
    /// without an event, replaced before it asks or built later, or a model the event's worker
    /// omits or no worker serves. A later pass can still fill a list it finds.
    /// Each value made counts as a new pool, so a stage keyed by that count (the hash ring)
    /// relearns the pool at its next keyed request.
    pub fn set_lists(&self, lists: Arc<dyn ModelLists>) {
        // The first hand-over stands.
        drop(self.lists.0.set(lists));
    }
}

impl InProcess {
    /// The bench's count: how many times the reports of `lent`'s list were
    /// converted under the document in force so far. It makes no value: a
    /// list the engine made no value of counts zero.
    #[doc(hidden)]
    #[must_use]
    pub fn conversions(&self, lent: LentList<'_>) -> u64 {
        let (number, mut cell) = (self.applied(), lent.cell);
        while let Some(made) = cell.0.get() {
            if made.under == number {
                return made.members.conversions();
            }
            cell = &made.next;
        }
        0
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/lists/tests.rs"]
pub(crate) mod tests;
