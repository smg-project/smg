use std::sync::Arc;
#[cfg(feature = "in-process")]
use std::sync::OnceLock;

#[cfg(feature = "in-process")]
use smg_worker::runtime::PoolRoutingSummary;
use smg_worker::{identity::basic::Worker, registry::Generation};

#[cfg(feature = "in-process")]
use super::reach::{ListReach, Reach};
#[cfg(feature = "in-process")]
use crate::engine::{FixedFacts, LentList, ListCell, Role};

/// The registry constructs a generation under its guard: take no lock there. With `in-process`
/// the worker crate builds each role's routing summary there without blocking
/// ([`PoolRoutingSummary::by_worker_type`]); `Objects` precomputes lists, facts and reach after
/// publication, with lazy fallback for stray writes. Membership changes publish fresh cells;
/// [`Generation::again`] shares the summaries and an initialized cut.
#[derive(Debug)]
pub struct Members {
    members: Arc<[Arc<dyn Worker>]>,
    /// One a role, over every member of the role.
    #[cfg(feature = "in-process")]
    summaries: [Option<Arc<PoolRoutingSummary>>; 4],
    #[cfg(feature = "in-process")]
    by_role: OnceLock<ByRole>,
}

/// A cut with the cells of one publication of it.
#[cfg(feature = "in-process")]
#[derive(Debug)]
struct ByRole {
    cut: Arc<Cut>,
    cells: [ListCell; 4],
}

impl Generation for Members {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        #[cfg(feature = "in-process")]
        let summaries = PoolRoutingSummary::by_worker_type(&members, |worker_type| {
            place(Role::from(worker_type))
        });
        Self {
            members,
            #[cfg(feature = "in-process")]
            summaries,
            #[cfg(feature = "in-process")]
            by_role: OnceLock::new(),
        }
    }

    fn again(&self) -> Self {
        Self {
            members: Arc::clone(&self.members),
            #[cfg(feature = "in-process")]
            summaries: self.summaries.clone(),
            #[cfg(feature = "in-process")]
            by_role: self
                .by_role
                .get()
                .map(|by_role| self.with_cells(Arc::clone(&by_role.cut)))
                .map_or_else(OnceLock::new, OnceLock::from),
        }
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.members
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(super) struct Stated {
    pub(super) facts: FixedFacts,
    pub(super) reach: Reach,
}

/// Workers, facts and reach must align at each position within a role.
#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(super) struct Cut {
    workers: [Arc<[Arc<dyn Worker>]>; 4],
    facts: [Box<[FixedFacts]>; 4],
    reach: [ListReach; 4],
    /// Indirection keeps the cell at two words while weak references retain the allocation.
    ring: OnceLock<Arc<MembersRing>>,
    pairs: pairs::PairSets,
    encode: OnceLock<Box<EncodeColumns>>,
}

#[cfg(feature = "in-process")]
const fn place(role: Role) -> usize {
    match role {
        Role::Single => 0,
        Role::Prefill => 1,
        Role::Decode => 2,
        Role::Encode => 3,
    }
}

#[cfg(feature = "in-process")]
impl ByRole {
    #[inline]
    fn lent(&self, at: usize) -> LentList<'_> {
        LentList {
            workers: &self.cut.workers[at],
            cell: &self.cells[at],
            facts: Some(&self.cut.facts[at]),
        }
    }
}

#[cfg(feature = "in-process")]
impl Members {
    /// `cut` with an empty cell a role. A role's cell carries the role's summary where the
    /// cut left no member of the role out: the summary is then of the list's own workers.
    fn with_cells(&self, cut: Arc<Cut>) -> ByRole {
        let cells = std::array::from_fn(|at| {
            let whole = |summary: &&Arc<PoolRoutingSummary>| summary.len() == cut.workers[at].len();
            ListCell::with_summary(self.summaries[at].as_ref().filter(whole).cloned())
        });
        ByRole { cut, cells }
    }

    #[inline]
    fn by_role_or_init(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> &ByRole {
        self.by_role
            .get_or_init(|| self.with_cells(self.cut(&state(&self.members))))
    }

    pub(super) fn precompute(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) {
        let _ = self.by_role_or_init(state);
    }

    #[inline]
    pub(super) fn cut_or_init(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> &Cut {
        &self.by_role_or_init(state).cut
    }

    /// `state` must supply one answer per member in registry order; `None` excludes that member.
    /// Only the first call runs `state`; concurrent calls wait.
    pub(super) fn lent(
        &self,
        role: Role,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> LentList<'_> {
        self.by_role_or_init(state).lent(place(role))
    }

    /// One entry per worker in [`Self::lent`] order. The same `state` contract applies.
    pub(super) fn reach(
        &self,
        role: Role,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> &ListReach {
        &self.cut_or_init(state).reach[place(role)]
    }

    /// Only the initializer calls `before` for a ring the host kept from an earlier generation.
    pub(super) fn ring(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
        before: impl FnOnce() -> Option<Arc<MembersRing>>,
    ) -> &Arc<MembersRing> {
        let by_role = self.by_role_or_init(state);
        let laid = || {
            let lists = (0..4).map(|at| by_role.lent(at));
            Arc::new(MembersRing::over(lists, before().as_deref()))
        };
        by_role.cut.ring.get_or_init(laid)
    }

    /// Check the count in every build. A short zip would silently omit workers.
    #[cfg(test)]
    pub(super) fn is_cut(&self) -> bool {
        self.by_role.get().is_some()
    }

    fn cut(&self, stated: &[Option<Stated>]) -> Arc<Cut> {
        assert_eq!(stated.len(), self.members.len(), "one answer a member");
        let mut workers: [Vec<Arc<dyn Worker>>; 4] = Default::default();
        let mut facts: [Vec<FixedFacts>; 4] = Default::default();
        let mut reach: [Vec<Reach>; 4] = Default::default();
        for (member, stated) in self.members.iter().zip(stated) {
            let Some(stated) = stated else {
                continue;
            };
            let at = place(Role::from(*member.worker_type()));
            workers[at].push(Arc::clone(member));
            facts[at].push(stated.facts);
            reach[at].push(stated.reach);
        }
        Arc::new(Cut {
            workers: workers.map(Into::into),
            facts: facts.map(Into::into),
            reach: reach.map(ListReach::new),
            ring: OnceLock::new(),
            pairs: pairs::PairSets::default(),
            encode: OnceLock::new(),
        })
    }
}

#[cfg(feature = "in-process")]
mod encode;
#[cfg(feature = "in-process")]
mod pairs;
#[cfg(feature = "in-process")]
mod ring;
#[cfg(feature = "in-process")]
pub use encode::EncodeColumns;
#[cfg(feature = "in-process")]
pub use pairs::OpenAdmission;
#[cfg(feature = "in-process")]
pub(crate) use ring::MembersRing;

#[cfg(test)]
#[path = "../../tests/unit/worker_host/members/tests/mod.rs"]
mod tests;
