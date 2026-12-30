use std::{
    fmt,
    sync::{Arc, OnceLock},
};

#[cfg(feature = "follower")]
use smg_worker::registry::PoolMemberIndex;
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    overflow::PoolOverflowRoster,
    runtime::{DecodeMembers, PoolRoutingSummary},
};
use tracing::warn;

use super::{InProcess, PoolMembers};
#[cfg(feature = "follower")]
use crate::engine::view::WorkerId;
use crate::engine::view::{FixedFacts, Phase};

#[derive(Clone)]
enum ListMeta {
    Summary(Arc<PoolRoutingSummary>),
    SummaryWithOverflow(Box<(Arc<PoolRoutingSummary>, Option<Arc<PoolOverflowRoster>>)>),
    Members(Box<DecodeMembers>),
    MembersWithOverflow(Box<(DecodeMembers, Arc<PoolOverflowRoster>)>),
    Overflow(Arc<PoolOverflowRoster>),
}

/// After [`InProcess::apply`], republish each list with a fresh cell carrying its summary
/// ([`Self::with_summary`]); field 1 holds it, and with `follower` field 2 indexes its workers.
#[derive(Default)]
pub struct ListCell(
    /// Boxed: a value is aligned to cache lines of its own for the word a
    /// pick writes, which would otherwise pad every list's cell.
    OnceLock<Box<Made>>,
    Option<ListMeta>,
    #[cfg(feature = "follower")] OnceLock<Arc<PoolMemberIndex>>,
);

impl fmt::Debug for ListCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut under = Vec::new();
        let mut next = self.0.get().map(Box::as_ref);
        while let Some(made) = next {
            under.push(made.under);
            next = made.next.get().map(|n| &**n);
        }
        let mut shown = f.debug_struct("ListCell");
        shown.field("values", &under.len()).field("under", &under);
        shown.finish()
    }
}

impl Drop for ListCell {
    /// The values fall one behind the other, not nested, so a long chain takes no deeper a stack.
    fn drop(&mut self) {
        if let Some(mut first) = self.0.take() {
            let mut next = first.next.take();
            while let Some(mut made) = next {
                next = made.next.take();
            }
        }
    }
}

impl ListCell {
    /// `summary` must cover every worker of the list and no other; with `None`, nonempty lists never stand.
    #[must_use]
    pub fn with_summary(summary: Option<Arc<PoolRoutingSummary>>) -> Self {
        Self::with_members(summary, DecodeMembers::default())
    }

    /// Lists without a summary publish their membership before the first decision.
    fn for_published(
        workers: &[Arc<dyn Worker>],
        summary: Option<Arc<PoolRoutingSummary>>,
    ) -> Self {
        match summary {
            Some(summary) => {
                let mut cell = Self::with_summary(Some(summary));
                if cell
                    .overflow_roster()
                    .is_some_and(|roster| !roster.covers(workers))
                {
                    cell = cell.with_overflow_roster(PoolOverflowRoster::from_workers(workers));
                }
                cell
            }
            None => Self::with_members(None, DecodeMembers::from_workers(workers)),
        }
    }

    /// A summary already owns the membership of the whole list.
    pub(crate) fn with_members(
        summary: Option<Arc<PoolRoutingSummary>>,
        decode_members: DecodeMembers,
    ) -> Self {
        let meta = match summary {
            Some(summary) => Some(ListMeta::Summary(summary)),
            None if decode_members.count() > 0 => Some(ListMeta::Members(Box::new(decode_members))),
            None => None,
        };
        Self(
            OnceLock::new(),
            meta,
            #[cfg(feature = "follower")]
            OnceLock::new(),
        )
    }

    /// Attaches a pre-built overflow roster for this cell's list without growing [`ListCell`].
    #[must_use]
    pub fn with_overflow_roster(mut self, roster: Option<Arc<PoolOverflowRoster>>) -> Self {
        self.1 = match (self.1.take(), roster) {
            (None, None) => None,
            (None, Some(roster)) => Some(ListMeta::Overflow(roster)),
            (Some(ListMeta::Summary(summary)), Some(roster)) => {
                if summary
                    .overflow_roster()
                    .is_some_and(|existing| Arc::ptr_eq(existing, &roster))
                {
                    Some(ListMeta::Summary(summary))
                } else {
                    Some(ListMeta::SummaryWithOverflow(Box::new((
                        summary,
                        Some(roster),
                    ))))
                }
            }
            (Some(ListMeta::Summary(summary)), None) => {
                if summary.overflow_roster().is_some() {
                    Some(ListMeta::SummaryWithOverflow(Box::new((summary, None))))
                } else {
                    Some(ListMeta::Summary(summary))
                }
            }
            (Some(ListMeta::SummaryWithOverflow(mut pair)), roster) => {
                let matches_summary = match (pair.0.overflow_roster(), roster.as_ref()) {
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                    (None, None) => true,
                    _ => false,
                };
                if matches_summary {
                    Some(ListMeta::Summary(pair.0))
                } else {
                    pair.1 = roster;
                    Some(ListMeta::SummaryWithOverflow(pair))
                }
            }
            (Some(ListMeta::Members(members)), Some(roster)) => {
                Some(ListMeta::MembersWithOverflow(Box::new((*members, roster))))
            }
            (Some(ListMeta::MembersWithOverflow(mut pair)), Some(roster)) => {
                pair.1 = roster;
                Some(ListMeta::MembersWithOverflow(pair))
            }
            (Some(ListMeta::MembersWithOverflow(pair)), None) => {
                Some(ListMeta::Members(Box::new(pair.0)))
            }
            (Some(ListMeta::Overflow(_)), Some(roster)) => Some(ListMeta::Overflow(roster)),
            (Some(ListMeta::Overflow(_)), None) => None,
            (existing, None) => existing,
        };
        self
    }

    /// The pre-built overflow roster attached to this cell, if any.
    #[inline]
    #[must_use]
    pub fn overflow_roster(&self) -> Option<&Arc<PoolOverflowRoster>> {
        match &self.1 {
            Some(ListMeta::SummaryWithOverflow(pair)) => pair.1.as_ref(),
            Some(ListMeta::MembersWithOverflow(pair)) => Some(&pair.1),
            Some(ListMeta::Overflow(roster)) => Some(roster),
            Some(ListMeta::Summary(summary)) => summary.overflow_roster(),
            _ => None,
        }
    }

    /// The pre-built routing summary attached to this cell, if any.
    #[inline]
    #[must_use]
    pub fn summary(&self) -> Option<&Arc<PoolRoutingSummary>> {
        match &self.1 {
            Some(ListMeta::Summary(summary)) => Some(summary),
            Some(ListMeta::SummaryWithOverflow(pair)) => Some(&pair.0),
            _ => None,
        }
    }

    /// Membership published independently of a routing summary.
    #[inline]
    pub(super) fn standalone_members(&self) -> Option<DecodeMembers> {
        match &self.1 {
            Some(ListMeta::Members(members)) => Some(**members),
            Some(ListMeta::MembersWithOverflow(pair)) => Some(pair.0),
            _ => None,
        }
    }

    /// Same list metadata and member index with an empty policy cell.
    #[must_use]
    pub fn again(&self) -> Self {
        Self(
            OnceLock::new(),
            self.1.clone(),
            #[cfg(feature = "follower")]
            self.2
                .get()
                .cloned()
                .map_or_else(OnceLock::new, OnceLock::from),
        )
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
        make: impl Fn(Option<&OnceLock<Arc<()>>>) -> PoolMembers,
    ) -> &'a PoolMembers {
        let first = self.0.get_or_init(|| {
            Box::new(Made {
                under: number,
                warned: false,
                members: make(None),
                next: OnceLock::new(),
            })
        });
        if first.under == number {
            return &first.members;
        }
        debug_assert!(
            Arc::ptr_eq(first.members.workers(), workers),
            "a cell is lent with the list it stands beside"
        );
        let live = Some(&first.members.live);
        let mut older = usize::from(first.under < base);
        let mut warned = first.warned;
        let mut made: &Made = first;
        loop {
            let mut filled = false;
            let warn = !warned && older >= CHAIN_WARN_DEPTH;
            let next = made.next.get_or_init(|| {
                filled = true;
                crate::sync_barrier::SyncBox::new(Made {
                    under: number,
                    warned: warn,
                    members: make(live),
                    next: OnceLock::new(),
                })
            });
            if filled && warn {
                warn_chain_growth(older);
            }
            if next.under == number {
                return &next.members;
            }
            debug_assert!(
                Arc::ptr_eq(next.members.workers(), workers),
                "a cell is lent with the list it stands beside"
            );
            warned |= next.warned;
            if next.under < base {
                older += 1;
            }
            made = next;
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
    /// Attaches a pre-built member index for this cell's list.
    #[must_use]
    pub fn with_member_index(mut self, index: Option<Arc<PoolMemberIndex>>) -> Self {
        self.2 = index.map_or_else(OnceLock::new, OnceLock::from);
        self
    }

    /// The member index attached to this cell, if any.
    #[inline]
    #[must_use]
    pub fn member_index(&self) -> Option<&Arc<PoolMemberIndex>> {
        self.2.get()
    }

    #[inline]
    pub(super) fn place_of(
        &self,
        workers: &Arc<[Arc<dyn Worker>]>,
        worker: &Arc<dyn Worker>,
    ) -> Option<usize> {
        #[cfg(all(test, feature = "follower"))]
        PLACE_SEARCHES.set(PLACE_SEARCHES.get() + 1);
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
        self.places(workers).position_of(workers, worker)
    }

    #[inline]
    pub(super) fn worker_by_id<'a>(
        &self,
        workers: &'a Arc<[Arc<dyn Worker>]>,
        id: WorkerId,
    ) -> Option<&'a Arc<dyn Worker>> {
        if workers.is_empty() {
            return None;
        }
        self.places(workers)
            .worker_by_url_fingerprint(workers, id.0)
    }

    fn places(&self, workers: &Arc<[Arc<dyn Worker>]>) -> &PoolMemberIndex {
        let places = self.2.get_or_init(|| PoolMemberIndex::lazy(workers));
        debug_assert!(
            places.covers(workers),
            "a cell is lent with the list it stands beside"
        );
        places
    }
}

struct Made {
    under: u64,
    warned: bool,
    members: PoolMembers,
    next: OnceLock<crate::sync_barrier::SyncBox<Made>>,
}

#[cfg(feature = "follower")]
pub(super) const WALKED: usize = 21;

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

    /// The pre-built overflow roster carried by this list's cell, if any.
    #[inline]
    #[must_use]
    pub fn overflow_roster(&self) -> Option<&'a Arc<PoolOverflowRoster>> {
        self.cell.overflow_roster()
    }

    /// The member index carried by this list's cell, if any.
    #[cfg(feature = "follower")]
    #[inline]
    #[must_use]
    pub fn member_index(&self) -> Option<&'a Arc<PoolMemberIndex>> {
        self.cell.member_index()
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

#[derive(Debug)]
enum StatedFacts {
    None,
    Owned(Box<[FixedFacts]>),
    Shared(Arc<[FixedFacts]>),
}

impl StatedFacts {
    fn as_deref(&self) -> Option<&[FixedFacts]> {
        match self {
            Self::None => None,
            Self::Owned(facts) => Some(facts),
            Self::Shared(facts) => Some(facts),
        }
    }

    fn again(&self) -> Self {
        match self {
            Self::None => Self::None,
            Self::Owned(facts) => Self::Owned(facts.clone()),
            Self::Shared(facts) => Self::Shared(Arc::clone(facts)),
        }
    }
}

/// [`Self::new`] reads no worker and takes no lock, so it fits under a registry's guard; a list
/// with facts reads its workers, so build it outside that guard.
#[derive(Debug)]
pub struct PublishedList {
    workers: Arc<[Arc<dyn Worker>]>,
    facts: StatedFacts,
    cell: ListCell,
}

impl PublishedList {
    /// Default facts and no summary; nonempty lists without a summary never stand.
    #[must_use]
    pub fn new(workers: Arc<[Arc<dyn Worker>]>) -> Self {
        Self::with_summary(workers, None)
    }

    /// `summary` must cover exactly `workers` ([`PoolRoutingSummary::from_workers`]); with `None`, nonempty lists never stand.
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
            facts: StatedFacts::None,
            cell,
        }
    }

    /// Facts from `facts_of` and no summary; nonempty lists without a summary never stand.
    #[must_use]
    pub fn with_facts(
        workers: Arc<[Arc<dyn Worker>]>,
        facts_of: impl FnMut(&Arc<dyn Worker>) -> FixedFacts,
    ) -> Self {
        let facts = workers.iter().map(facts_of).collect();
        Self::stating_shared(workers, facts, None)
    }

    /// Workers with `facts` and no summary (nonempty lists never stand); panics if counts differ.
    #[must_use]
    pub fn stating(workers: Arc<[Arc<dyn Worker>]>, facts: Box<[FixedFacts]>) -> Self {
        Self::stating_with_summary(workers, facts, None)
    }

    /// [`Self::stating`] with `summary`, which must cover exactly `workers`.
    #[must_use]
    pub fn stating_with_summary(
        workers: Arc<[Arc<dyn Worker>]>,
        facts: Box<[FixedFacts]>,
        summary: Option<Arc<PoolRoutingSummary>>,
    ) -> Self {
        Self::from_stated(workers, StatedFacts::Owned(facts), summary)
    }

    /// [`Self::stating_with_summary`] over shared `facts` that [`Self::again`] keeps without copying.
    #[must_use]
    pub fn stating_shared(
        workers: Arc<[Arc<dyn Worker>]>,
        facts: Arc<[FixedFacts]>,
        summary: Option<Arc<PoolRoutingSummary>>,
    ) -> Self {
        Self::from_stated(workers, StatedFacts::Shared(facts), summary)
    }

    fn from_stated(
        workers: Arc<[Arc<dyn Worker>]>,
        facts: StatedFacts,
        summary: Option<Arc<PoolRoutingSummary>>,
    ) -> Self {
        assert_eq!(
            facts.as_deref().map_or(0, <[FixedFacts]>::len),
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
            facts,
            cell,
        }
    }

    /// Same workers and fixed facts with a fresh [`ListCell`].
    #[must_use]
    pub fn again(&self) -> Self {
        Self {
            workers: Arc::clone(&self.workers),
            facts: self.facts.again(),
            cell: self.cell.again(),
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

    /// Attaches a pre-built overflow roster covering `self.workers()`, rejecting mismatched ones.
    #[must_use]
    pub fn with_overflow_roster(mut self, roster: Option<Arc<PoolOverflowRoster>>) -> Self {
        if roster
            .as_ref()
            .is_some_and(|roster| !roster.covers(&self.workers))
        {
            return self;
        }
        self.cell = self.cell.with_overflow_roster(roster);
        self
    }

    /// The pre-built overflow roster attached to this list, if any.
    #[inline]
    #[must_use]
    pub fn overflow_roster(&self) -> Option<&Arc<PoolOverflowRoster>> {
        self.cell.overflow_roster()
    }

    /// Attaches a pre-built member index covering `self.workers()`.
    #[cfg(feature = "follower")]
    #[must_use]
    pub fn with_member_index(mut self, index: Option<Arc<PoolMemberIndex>>) -> Self {
        debug_assert!(
            index
                .as_ref()
                .is_none_or(|index| index.covers(&self.workers)),
            "a list's member index must cover its workers"
        );
        self.cell = self.cell.with_member_index(index);
        self
    }

    /// The member index attached to this list, if any.
    #[cfg(feature = "follower")]
    #[inline]
    #[must_use]
    pub fn member_index(&self) -> Option<&Arc<PoolMemberIndex>> {
        self.cell.member_index()
    }
}

/// A program's worker lists by model, as the engine is handed them: each list with its cell and
/// with what the program knows of its workers.
pub trait ModelLists: fmt::Debug + Send + Sync + 'static {
    /// Hold no registry guard while calling `hand`, which reads each worker of a list it fills, and
    /// do not wait here: waiting blocks event handling and load snapshot updates. A filled cell
    /// keeps its facts, so pass no list whose facts wait on a membership change not yet recorded.
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>));

    /// The lists that a request of `model` lends now, by its phase: one list alone, or a pair's
    /// prefills and decodes and then its encoders. The upkeep joins those of each phase that the
    /// document places to the load limits. Hand none where a request finds no worker: one waiting
    /// request at a time then has a turn with nothing booked, as where none is ever handed, the
    /// default. Return `true` in [`Self::hands_pools`], and do not wait: the task stands still.
    fn pools_of(&self, _model: &str, _hand: &mut dyn FnMut(Phase, &[LentList<'_>])) {}

    /// Whether [`Self::pools_of`] hands pools for upkeep, leaving quiet staffed rooms to the sweep.
    fn hands_pools(&self) -> bool {
        false
    }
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
        let number = self.applied();
        let mut next = lent.cell.0.get().map(Box::as_ref);
        while let Some(made) = next {
            if made.under == number {
                return made.members.conversions();
            }
            next = made.next.get().map(|n| &**n);
        }
        0
    }
}

#[cfg(all(test, feature = "follower"))]
thread_local!(pub(super) static PLACE_SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/lists/tests.rs"]
pub(crate) mod tests;
