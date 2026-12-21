use std::{
    fmt,
    sync::{Arc, OnceLock},
};

#[cfg(feature = "follower")]
use rustc_hash::{FxBuildHasher, FxHashMap};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    runtime::{DecodeMembers, PoolRoutingSummary},
};
use tracing::warn;

use super::{InProcess, PoolMembers};
use crate::engine::view::FixedFacts;

#[derive(Debug)]
struct ListMeta {
    summary: Option<Arc<PoolRoutingSummary>>,
    decode_members: DecodeMembers,
}

/// After [`InProcess::apply`], a host must publish each worker list again with a fresh cell;
/// otherwise each apply appends a value that stays allocated and walked past.
#[derive(Default)]
pub struct ListCell(
    /// Boxed: a value is aligned to cache lines of its own for the word a
    /// pick writes, which would otherwise pad every list's cell.
    OnceLock<Box<Made>>,
    Option<Box<ListMeta>>,
    #[cfg(feature = "follower")] OnceLock<Box<Places>>,
);

impl fmt::Debug for ListCell {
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
    /// The values fall one behind the other, not nested, so a long chain takes no deeper a stack.
    fn drop(&mut self) {
        let mut next = self.0.take();
        while let Some(mut made) = next {
            next = made.next.0.take();
        }
    }
}

impl ListCell {
    /// The engine reads `summary` in place of asking each worker of the list, so it must be the
    /// summary of that list's workers. A cell built from `None` carries no decode membership.
    #[must_use]
    pub fn with_summary(summary: Option<Arc<PoolRoutingSummary>>) -> Self {
        let decode_members = summary
            .as_deref()
            .map_or_default(PoolRoutingSummary::decode_members);
        Self::with_members(summary, decode_members)
    }

    /// The engine reads `summary` in place of asking each worker of the list, so it must be the
    /// summary of `workers`.
    #[must_use]
    pub(crate) fn for_published(
        workers: &[Arc<dyn Worker>],
        summary: Option<Arc<PoolRoutingSummary>>,
    ) -> Self {
        let decode_members = summary.as_ref().map_or_else(
            || DecodeMembers::from_workers(workers),
            |s| s.decode_members(),
        );
        Self::with_members(summary, decode_members)
    }

    #[must_use]
    pub(crate) fn with_members(
        summary: Option<Arc<PoolRoutingSummary>>,
        decode_members: DecodeMembers,
    ) -> Self {
        let meta = (summary.is_some() || decode_members.count() > 0).then(|| {
            Box::new(ListMeta {
                summary,
                decode_members,
            })
        });
        Self(
            OnceLock::new(),
            meta,
            #[cfg(feature = "follower")]
            OnceLock::new(),
        )
    }

    /// The pre-built routing summary attached to this cell, if any.
    #[inline]
    #[must_use]
    pub fn summary(&self) -> Option<&Arc<PoolRoutingSummary>> {
        self.1.as_deref().and_then(|meta| meta.summary.as_ref())
    }

    #[inline]
    pub(super) fn decode_members(&self) -> DecodeMembers {
        self.1.as_deref().map_or_default(|meta| meta.decode_members)
    }

    #[inline]
    pub(super) fn first_under(&self, number: u64) -> Option<&PoolMembers> {
        match self.0.get() {
            Some(made) if made.under == number => Some(&made.members),
            _ => None,
        }
    }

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

struct Made {
    under: u64,
    warned: bool,
    members: PoolMembers,
    next: ListCell,
}

#[cfg(feature = "follower")]
pub(super) const WALKED: usize = 21;

#[cfg(feature = "follower")]
struct Places {
    list: Arc<[Arc<dyn Worker>]>,
    by_address: FxHashMap<usize, usize>,
}

#[cfg(feature = "follower")]
impl Places {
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

    fn are_of(&self, workers: &Arc<[Arc<dyn Worker>]>) -> bool {
        Arc::ptr_eq(&self.list, workers)
    }

    fn place_of(&self, workers: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>) -> Option<usize> {
        let &place = self.by_address.get(&address(worker))?;
        Arc::ptr_eq(workers.get(place)?, worker).then_some(place)
    }
}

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
    pub workers: &'a Arc<[Arc<dyn Worker>]>,
    pub cell: &'a ListCell,
    /// A count mismatch panics on every fill attempt and caches no value; set [`FixedFacts::id`]
    /// for all workers across all lists or none, with no repeats per list.
    pub facts: Option<&'a [FixedFacts]>,
}

impl<'a> LentList<'a> {
    /// A list and the cell its program keeps beside it, with no facts of its workers: every worker
    /// then states the default ([`Self::facts`]).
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

/// Never zero, which states none, and under 16,777,216, where a controller's own numbers begin.
#[inline]
#[must_use]
pub const fn wire_number(runtime: RuntimeType, connection: ConnectionMode) -> u32 {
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

/// [`Self::new`] reads no worker and takes no lock, so it fits under a registry's guard; a list
/// with facts reads its workers, so build it outside that guard.
#[derive(Debug)]
pub struct PublishedList {
    workers: Arc<[Arc<dyn Worker>]>,
    facts: Option<Box<[FixedFacts]>>,
    cell: ListCell,
}

impl PublishedList {
    /// `workers` published with nothing stated of them: each states the default.
    #[must_use]
    pub fn new(workers: Arc<[Arc<dyn Worker>]>) -> Self {
        Self::with_summary(workers, None)
    }

    /// The engine reads `summary` in place of asking each worker, so it must be the summary of
    /// these workers; with `None` it asks the workers.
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
        let cell = ListCell::for_published(&workers, summary);
        Self {
            workers,
            facts: None,
            cell,
        }
    }

    /// `workers` published with what `facts_of` states of each: asked once a worker, in the list's
    /// order.
    #[must_use]
    pub fn with_facts(
        workers: Arc<[Arc<dyn Worker>]>,
        facts_of: impl FnMut(&Arc<dyn Worker>) -> FixedFacts,
    ) -> Self {
        let facts = workers.iter().map(facts_of).collect();
        Self::stating(workers, facts)
    }

    /// `workers` published with `facts`, one per worker in the list's order; panics if the counts
    /// differ.
    #[must_use]
    pub fn stating(workers: Arc<[Arc<dyn Worker>]>, facts: Box<[FixedFacts]>) -> Self {
        Self::stating_with_summary(workers, facts, None)
    }

    /// [`Self::stating`] with `summary`, which must be the pre-built routing summary of `workers`.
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
        let cell = ListCell::for_published(&workers, summary);
        Self {
            workers,
            facts: Some(facts),
            cell,
        }
    }

    /// The list, lent with its cell and its facts.
    #[inline]
    #[must_use]
    pub fn lent(&self) -> LentList<'_> {
        LentList {
            workers: &self.workers,
            cell: &self.cell,
            facts: self.facts.as_deref(),
        }
    }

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

/// A program's worker lists by model, as the engine is handed them: each list with its cell and
/// with what the program knows of its workers.
pub trait ModelLists: fmt::Debug + Send + Sync + 'static {
    /// Hold no registry guard while calling `hand`, which reads each worker of a list it fills, and
    /// do not wait here: waiting blocks event handling and load snapshot updates. A filled cell
    /// keeps its facts, so pass no list whose facts wait on a membership change not yet recorded.
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>));
}

#[derive(Debug, Default)]
pub(super) struct HandedLists(OnceLock<Arc<dyn ModelLists>>);

impl HandedLists {
    pub(super) fn get(&self) -> Option<&Arc<dyn ModelLists>> {
        self.0.get()
    }
}

impl InProcess {
    /// Registers the program's worker lists; only the first call counts.
    pub fn set_lists(&self, lists: Arc<dyn ModelLists>) {
        drop(self.lists.0.set(lists));
    }
}

impl InProcess {
    /// The bench's count: how many times the reports of `lent`'s list were converted under the
    /// document in force so far.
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
