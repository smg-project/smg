//! The cell a program keeps beside each worker list it publishes, and the
//! engine's value of the list in it.
//!
//! A program that decides in its own process keeps its workers in the lists
//! its registry publishes: one shared list of worker objects for a model at
//! each membership change, and the lists the program derives from that one.
//! The engine keeps one value of each list ([`PoolMembers`]). This is where
//! that value lives and how the engine comes to it:
//!
//! - [`ListCell`] is the cell: one beside each list, in the program's own
//!   value of a membership generation, empty when the list is published.
//! - [`LentList`] is a list lent with its cell and with what the program
//!   knows of the list's workers beside their objects: how a program names
//!   a list to the engine.
//! - [`PublishedList`] is a list with its cell and its facts in one value:
//!   what a program keeps of a list it publishes, and lends from.
//! - [`ModelLists`] is the program's side: for a model, each list published
//!   so far, lent so. A program hands it once, beside the engine's start
//!   ([`InProcess::set_lists`]), and the engine's own task fills a
//!   model's cells through it, ahead of the model's requests.
//! - [`InProcess::members_of`] is the engine's read of a lent list: the
//!   value the cell holds under the document in force, made first where
//!   it holds none. That read stands beside the document it reads under,
//!   and the cell's part of it stands here.
//!
//! The engine keeps no list and no value of one. A value made here lives in
//! its cell, and falls with the list that the cell stands beside.
//!
//! A value is made under one applied document, by the engine that decides
//! under it. A cell holds a value for each document its list is asked
//! under, and an engine reads the one made under its own.
//!
//! Where the build follows a controller (the feature `follower`), a cell
//! holds one thing more, of no document: the places of a long list's
//! workers by address, which a host under a controller finds an answer's
//! workers by ([`ListCell`]).

use std::{
    fmt,
    sync::{Arc, OnceLock},
};

#[cfg(feature = "follower")]
use rustc_hash::{FxBuildHasher, FxHashMap};
use smg_worker::identity::basic::Worker;

use super::{InProcess, PoolMembers};
use crate::engine::view::FixedFacts;

/// The cell beside one worker list: empty when the list is published, and
/// from the list's first ask on the value each asking engine made of it.
///
/// A program keeps one beside each list it publishes, in its value of a
/// membership generation. It makes the cell empty where it builds that
/// value, which takes no lock and reads no worker. What the cell holds
/// falls with the program's value, as the list does: a membership change
/// publishes the next list with an empty cell of its own. A cell is lent
/// with the list it stands beside ([`LentList`]).
///
/// A value is made under one applied document, by the engine that decides
/// under it, and an engine reads the value made under its own document and
/// no other. So a cell holds one value for
/// each applied document that asked its list, of one engine or of several,
/// until the list is published again. A value is neither freed nor moved
/// while its list stands: a decision under way keeps the one it read.
/// Nothing else bounds them. A host that applies a document while its
/// lists stand grows each asked cell by one value an apply, the newest
/// last, and a read walks past each value made before its own. A host for
/// which that matters publishes its lists again behind an apply: the lists
/// published then stand beside empty cells.
///
/// The engine asks a cell inside the decision or the pick that is lent
/// its list ([`WorkerLists`](super::WorkerLists),
/// [`InProcess::pick`]), where it decides over the list. The first ask
/// under a document fills the cell: it reads each worker's registration
/// and writes the list's records, so its cost grows with the list. Where
/// the program handed its lists ([`InProcess::set_lists`]), the
/// engine's own task asks first, off the path of a request, behind the
/// registry's word of the membership change. Else, and for a request that
/// comes ahead of the task, the request that asks first pays the fill.
/// Every later ask is one read and one compare of the document's number
/// where its value is the cell's first. For a value made behind that one
/// the ask walks from the cell again, at one more of both for each value
/// up to its own. A program asks the engine for no value of a list.
///
/// A host under a controller places a request on the workers an answer
/// names, and finds each of them in the request's lists. Where the build
/// follows a controller (the feature `follower`), the cell of a list of
/// more than twenty-one workers holds what that takes: the places of the
/// list's workers by the addresses of their objects. The first such answer
/// over the list makes them, on its request's thread, and every later one
/// looks a worker up in them. They are a map of under forty bytes a worker
/// and are never written again: the list beside them does not change. A
/// shorter list is walked, and its cell holds none.
///
/// The cell is two words in the program's value, filled or empty. A build
/// that follows a controller adds two for the places: four words there, in
/// the cell of every list, asked or not. Each value stands in an allocation
/// of its own: it is aligned to cache lines of its own, for the word a pick
/// writes, and a cell that held it in place would give the program's value
/// that alignment and that size for every list, asked or not. The places
/// stand in an allocation of their own too.
#[derive(Default)]
pub struct ListCell(
    OnceLock<Box<Made>>,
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
    /// fall of the one made before it: a cell holds as many values as
    /// documents asked its list, and their fall takes no deeper a stack.
    fn drop(&mut self) {
        let mut next = self.0.take();
        while let Some(mut made) = next {
            next = made.next.0.take();
        }
    }
}

impl ListCell {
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
        workers: &Arc<[Arc<dyn Worker>]>,
        make: impl Fn() -> PoolMembers,
    ) -> &'a PoolMembers {
        let mut cell = self;
        loop {
            let made = cell.0.get_or_init(|| {
                Box::new(Made {
                    under: number,
                    members: make(),
                    next: Self::default(),
                })
            });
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
            cell = &made.next;
        }
    }
}

#[cfg(feature = "follower")]
impl ListCell {
    /// The first place of `worker` in `workers`, the list the cell is lent
    /// with: what a walk of the list answers, and `None` for a worker the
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

    /// [`Self::place_of`] for a list too long to walk, by the list's places
    /// ([`Places`]). The first ask makes them into the cell, once a list:
    /// several may come here at once for an empty cell, and one of them
    /// makes the places while the others wait. A build with debug
    /// assertions holds the places to the list they were made of, as
    /// [`Self::found_or_made`] holds a value. It stands outside its
    /// caller's code, so that a short list's walk stands there alone.
    #[inline(never)]
    fn looked_up(
        &self,
        workers: &Arc<[Arc<dyn Worker>]>,
        worker: &Arc<dyn Worker>,
    ) -> Option<usize> {
        let places = self.1.get_or_init(|| Box::new(Places::of(workers)));
        debug_assert!(
            places.are_of(workers),
            "a cell is lent with the list it stands beside"
        );
        places.place_of(workers, worker)
    }
}

/// One value of a list in its cell: the engine's value, the number of the
/// applied document it was made under, and the cell of the value made
/// behind it under another number.
struct Made {
    under: u64,
    members: PoolMembers,
    next: ListCell,
}

/// A list of this many workers or fewer is walked for a worker's place, and
/// no places are made of it. The number is the count's: a lookup costs what
/// a walk of a list this long costs, so a longer list is found faster by its
/// places and a shorter one by the walk. The cell of a small fleet's list
/// keeps nothing.
#[cfg(feature = "follower")]
pub(super) const WALKED: usize = 21;

/// The places of a list's workers by the addresses of their objects, and
/// the list they are of: what a cell holds beside the engine's values.
///
/// An answer names a worker by its record, and its host holds one object
/// for the record. Where that object stands in a lent list is looked up
/// here, in place of a walk that compares every worker's address.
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

/// A worker list lent with its cell and its facts: a shared list the
/// program's registry published, or one the program derived from it, the
/// cell the program keeps beside that list, and what the program knows of
/// the list's workers beside their objects.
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
    /// What the program knows of each worker beside its object
    /// ([`FixedFacts`]): one a worker, as many as the list and in its
    /// order. `None` from a program that knows nothing of its workers:
    /// every worker of the list then states the default.
    ///
    /// A program makes them once a list, with the list's workers at hand,
    /// and keeps them beside the list for as long as it stands. Where a
    /// registry makes the program's value of a generation under its own
    /// guard, the program makes them behind that, at the list's first
    /// lending or by what ordered the membership change: no member is read
    /// under the guard. They are read where the list's cell is filled: by
    /// the engine's own task ahead of the list's requests
    /// ([`ModelLists::lists_of`]), or inside the first decision or pick
    /// that asks it, and nowhere else.
    ///
    /// An id the program states of a worker ([`FixedFacts::id`]) rides
    /// them: the list's records carry it at the worker's place. A program
    /// states one for every worker of its lists or for none, and no id
    /// twice in a list. A build with debug assertions checks each list on
    /// its own, where its value is made, and refuses one lent otherwise; a
    /// release build does not look.
    ///
    /// Facts of another count than the list are an error of the program,
    /// refused where the list's value is made, in every build, and the cell
    /// takes no value, so every later ask of the list lent so is refused
    /// again. The refusal is a panic. A pick passes it to its caller
    /// ([`InProcess::pick`]), and so does a pair's or an encode
    /// request's own `decide`, which a host calls itself. A decision
    /// through one of the engine's entries is answered
    /// `DecisionRefused::Faulted` and counted with the engine's faults: the
    /// entry catches the panic. The engine's task holds it and counts it
    /// with its own ([`InProcess::upkeep_faults`]).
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
}

/// A worker list as a program publishes it: the list, the cell beside it,
/// and what the program states of the list's workers. It is what a program
/// keeps of each list it lends. [`Self::lent`] lends the three together,
/// so the cell goes out with no other list than its own.
///
/// A program builds one where it has the list at hand. [`Self::new`] states
/// nothing, reads no worker and takes no lock: it fits where a registry
/// makes the program's value of a generation under its own guard. A list
/// with facts is built with its workers read, so behind that guard: at the
/// list's first lending, in a once-cell of the program's value. Its facts
/// are whole from then on, and a lending reads that one cell and no second
/// one in here.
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
        Self {
            workers,
            facts: None,
            cell: ListCell::default(),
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
    /// refused here in every build: a list lent so would be refused at
    /// each ask of it ([`LentList::facts`]).
    #[must_use]
    pub fn stating(workers: Arc<[Arc<dyn Worker>]>, facts: Box<[FixedFacts]>) -> Self {
        assert_eq!(
            facts.len(),
            workers.len(),
            "a list is published with one fact a worker"
        );
        Self {
            workers,
            facts: Some(facts),
            cell: ListCell::default(),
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
}

/// A program's worker lists by model, as the engine is handed them: each
/// list with its cell and with what the program knows of its workers.
///
/// A program implements it over its registry. The lists, their cells and
/// their facts live in the program's own value of a membership generation,
/// and an implementation lends them from there: nothing is copied for the
/// engine.
pub trait ModelLists: fmt::Debug + Send + Sync + 'static {
    /// Hands `hand` each list of `model`'s workers that the program has
    /// published so far, with the list's cell and facts: the model's shared
    /// list, and each list the program derived from it. A model the program
    /// holds no worker of is handed nothing.
    ///
    /// A program that builds a derived list at its first use hands the lists
    /// built so far. A list built later is not lost: its cell is filled at
    /// the list's first ask.
    ///
    /// Each list is lent for the length of one call of `hand`. The
    /// engine's own task calls this, off the path of a request, to fill a
    /// model's cells ahead of the model's requests
    /// ([`InProcess::set_lists`]): `hand` asks each list's value under
    /// the engine's document, and so fills a cell that holds none. No
    /// decision calls this.
    ///
    /// `hand` reads each worker of a list it fills, so an implementation
    /// calls it under no guard of its registry. `hand` does not panic: a
    /// list it refuses is held and counted on the engine's side. The call
    /// runs on the task's own loop, which hears no word and keeps no newer
    /// load snapshot meanwhile, so an implementation does not wait in it.
    ///
    /// What `hand` is handed, it fills with the facts lent. The task asks
    /// behind the registry's word of a membership change, which can be
    /// ahead of the program's own record of that change. So a program that
    /// makes a list's facts of such a record hands the list once the record
    /// stands, and nothing of the model until then: a cell filled with
    /// facts that are not whole keeps them for as long as its list stands.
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
    /// Hands the engine its program's worker lists, once, at the program's
    /// start: beside the engine's own start ([`Self::start`]), which does
    /// not take them yet. A later call is ignored.
    ///
    /// The engine's own task then fills a model's cells ahead of the
    /// model's requests ([`Self::run`]), by the registry the program handed
    /// ([`Self::set_registry`]). Behind a word of a registration, a
    /// replacement or a removal it asks the lists of each model the word's
    /// worker serves ([`ModelLists::lists_of`]), and behind a whole read of
    /// the registry the lists of each model a standing worker serves. It
    /// asks each handed list's value under the engine's document. A cell
    /// that holds none is filled there, off the path of a request, and the
    /// request that asks the list first reads a filled cell. Words that
    /// stand ready together are heard first, and their models are asked
    /// behind the last of them, each once. The task's upkeep asks what is
    /// owed at that minute, with words still standing: a model asked there
    /// is asked again behind the last word, and that ask reads the cell.
    ///
    /// The task asks behind a word alone, and it asks the lists that stand
    /// at its ask. So these are filled ahead only where a later ask of
    /// their model finds them, and by their first request otherwise, as
    /// under an engine handed no lists:
    ///
    /// - A list a request asks ahead of the task: the task hears the
    ///   registry's word some time behind the registry's write.
    /// - A list published again ahead of the task's ask: the task fills
    ///   the newer one, and a request that still holds the older fills it.
    /// - A list published with no word of the registry. The worker crate's
    ///   registry publishes each model's list again where a worker's model
    ///   cards are refreshed, and sends no event of it.
    /// - A list of a model its word's worker does not state. A worker
    ///   names its models by its cards of the minute, and the worker
    ///   crate's registry keeps a worker in the list of a model its
    ///   refreshed cards left out, until the worker is removed.
    /// - A list the program lends under no model a worker serves, such as
    ///   a list of every worker for a request that names no model.
    /// - A list the program builds behind the task's ask.
    ///
    /// The task runs the program's `lists_of` and each fill on its own
    /// loop: meanwhile it hears no word and keeps no newer load snapshot.
    /// Each value made counts as a pool made, as one a request makes: a
    /// stage that keeps what it learned of a pool by that count, as the
    /// hash ring's does on its own walk, learns each pool again at its
    /// next keyed request.
    ///
    /// A panic in a fill is held and counted ([`Self::upkeep_faults`]). A
    /// list lent with facts of another count than its workers costs its
    /// own fill alone, and the refusal does not unwind into the program's
    /// code. A panic of the program's own code in `lists_of` costs the
    /// lists of that model it had not handed. The stages are told the word
    /// all the same, and the task goes on.
    ///
    /// Lists handed behind the task's first poll are taken all the same.
    /// At its next upkeep the task asks the lists of every model a standing
    /// worker serves, once, and each word from then on asks its own. So a
    /// caller may rely on this: the lists that stand are filled within one
    /// upkeep of the call, and a request that comes sooner fills its own
    /// list, as under an engine handed no lists. A call ahead of the
    /// task's first poll costs nothing more: the task's first whole read
    /// of the registry asks them.
    ///
    /// An engine handed lists and no registry fills nothing ahead.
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
