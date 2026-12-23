use std::{
    fmt,
    sync::{Arc, OnceLock},
};

#[cfg(feature = "follower")]
use smg_worker::registry::PoolMemberIndex;
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    runtime::{DecodeMembers, PoolRoutingSummary},
};
use tracing::warn;

use super::{InProcess, PoolMembers};
#[cfg(feature = "follower")]
use crate::engine::view::WorkerId;
use crate::engine::view::{FixedFacts, Role};

enum ListMeta {
    Role(Role),
    Summary(Arc<PoolRoutingSummary>, Option<Role>),
    Members(Box<DecodeMembers>, Option<Role>),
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
            Some(summary) => Self::with_summary(Some(summary)),
            None => Self::with_members(None, DecodeMembers::from_workers(workers)),
        }
    }

    /// A summary already owns the membership of the whole list.
    pub(crate) fn with_members(
        summary: Option<Arc<PoolRoutingSummary>>,
        decode_members: DecodeMembers,
    ) -> Self {
        let meta = match summary {
            Some(summary) => Some(ListMeta::Summary(summary, None)),
            None if decode_members.count() > 0 => {
                Some(ListMeta::Members(Box::new(decode_members), None))
            }
            None => None,
        };
        Self(
            OnceLock::new(),
            meta,
            #[cfg(feature = "follower")]
            OnceLock::new(),
        )
    }

    /// Attaches the list's worker role for O(1) lookup, including on empty lists.
    #[must_use]
    pub fn with_role(mut self, role: Role) -> Self {
        self.1 = Some(match self.1.take() {
            None | Some(ListMeta::Role(_)) => ListMeta::Role(role),
            Some(ListMeta::Summary(summary, _)) => ListMeta::Summary(summary, Some(role)),
            Some(ListMeta::Members(members, _)) => ListMeta::Members(members, Some(role)),
        });
        self
    }

    /// The worker role attached to this cell, if any.
    #[inline]
    #[must_use]
    pub fn role(&self) -> Option<Role> {
        match &self.1 {
            Some(ListMeta::Role(role)) => Some(*role),
            Some(ListMeta::Summary(_, role) | ListMeta::Members(_, role)) => *role,
            None => None,
        }
    }

    /// The pre-built routing summary attached to this cell, if any.
    #[inline]
    #[must_use]
    pub fn summary(&self) -> Option<&Arc<PoolRoutingSummary>> {
        match &self.1 {
            Some(ListMeta::Summary(summary, _)) => Some(summary),
            _ => None,
        }
    }

    /// Membership published independently of a routing summary.
    #[inline]
    pub(super) fn standalone_members(&self) -> Option<DecodeMembers> {
        match &self.1 {
            Some(ListMeta::Members(members, _)) => Some(**members),
            _ => None,
        }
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
        let mut cell = self;
        let mut live: Option<&OnceLock<Arc<()>>> = None;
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
                    members: make(live),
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
            live.get_or_insert(&made.members.live);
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
    next: ListCell,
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

/// [`Self::new`] reads no worker and takes no lock, so it fits under a registry's guard; a list
/// with facts reads its workers, so build it outside that guard.
#[derive(Debug)]
pub struct PublishedList {
    workers: Arc<[Arc<dyn Worker>]>,
    facts: Option<Box<[FixedFacts]>>,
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
            facts: None,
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
        Self::stating(workers, facts)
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

    /// Attaches the list's worker role for O(1) lookup, including on empty lists.
    #[must_use]
    pub fn with_role(mut self, role: Role) -> Self {
        self.cell = self.cell.with_role(role);
        self
    }

    /// The worker role attached to this list, if any.
    #[inline]
    #[must_use]
    pub fn role(&self) -> Option<Role> {
        self.cell.role()
    }

    /// The pre-built routing summary attached to this list, if any.
    #[inline]
    #[must_use]
    pub fn summary(&self) -> Option<&Arc<PoolRoutingSummary>> {
        self.cell.summary()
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
    /// Defaults to handing nothing so a host can opt into [`Self::role_lists_of`] restaffing
    /// without turning on off-request-path fill-ahead.
    fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

    /// Hands each current list of `model` for `role`, or an empty list when that role has no
    /// worker. Hold no registry guard while calling `hand`; the engine calls this off the request
    /// path to keep staffed load limits current across membership changes.
    fn role_lists_of(&self, _model: &str, _role: Role, _hand: &mut dyn FnMut(LentList<'_>)) {}

    /// Canonical model id for an active alias, or `None` when `model` resolves to itself. The
    /// engine calls this under its admission lock, on the request path too: do not wait here or
    /// call back into the engine.
    fn resolve_model_alias(&self, _model: &str) -> Option<Arc<str>> {
        None
    }

    /// Monotonic generation bumped whenever [`Self::resolve_model_alias`] may change for any
    /// model, or `None` when the host does not track alias changes. The engine calls this under
    /// its admission lock, on the request path too: do not wait here or call back into the engine.
    fn model_alias_generation(&self) -> Option<u64> {
        None
    }

    /// Whether `worker` is currently published under `model` (following an active alias to its
    /// canonical model), or `None` when the host does not expose an O(1) membership index here.
    /// The engine calls this under its admission lock, on the request path too: do not wait here
    /// or call back into the engine.
    fn model_has_worker(&self, _model: &str, _worker: &Arc<dyn Worker>) -> Option<bool> {
        None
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
