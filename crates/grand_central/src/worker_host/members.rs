//! Registry generations and the lists a host lends to the in-process engine.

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

/// The registry constructs a generation under its guard. Read no member and take no lock
/// there. With `in-process`, defer cutting role lists, facts and reach until first use.
/// Each list keeps its own cell for the generation's lifetime. Membership changes publish
/// a new generation with empty cells; [`Generation::again`] shares an initialized cut.
#[derive(Debug)]
pub struct Members {
    members: Arc<[Arc<dyn Worker>]>,
    #[cfg(feature = "in-process")]
    by_role: OnceLock<Arc<Cut>>,
    #[cfg(feature = "in-process")]
    cells: OnceLock<[ListCell; 4]>,
}

impl Generation for Members {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self {
            members,
            #[cfg(feature = "in-process")]
            by_role: OnceLock::new(),
            #[cfg(feature = "in-process")]
            cells: OnceLock::new(),
        }
    }

    fn again(&self) -> Self {
        Self {
            members: Arc::clone(&self.members),
            #[cfg(feature = "in-process")]
            by_role: self
                .by_role
                .get()
                .cloned()
                .map_or_else(OnceLock::new, OnceLock::from),
            #[cfg(feature = "in-process")]
            cells: OnceLock::new(),
        }
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.members
    }
}

/// The holder supplies row facts and [`Reach`] (wires and gateways) together.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(super) struct Stated {
    pub(super) facts: FixedFacts,
    pub(super) reach: Reach,
}

/// Membership-derived projections shared across policy-only republishes.
/// Workers, facts and reach must align at each position within a role.
#[cfg(feature = "in-process")]
#[derive(Debug)]
pub(super) struct Cut {
    workers: [Arc<[Arc<dyn Worker>]>; 4],
    facts: [Box<[FixedFacts]>; 4],
    reach: [ListReach; 4],
    summaries: [Option<Arc<PoolRoutingSummary>>; 4],
    /// Indirection keeps the cell at two words while weak references retain the allocation.
    /// The host can keep the ring for reuse past this generation.
    ring: OnceLock<Arc<MembersRing>>,
    /// One set of prefill and decode pair classes per pairing mode.
    pairs: pairs::PairSets,
    /// Derived on first use for decisions over the encoder and prefill lists.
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
impl Members {
    #[inline]
    pub(super) fn cut_or_init(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> &Cut {
        self.by_role.get_or_init(|| self.cut(&state(&self.members)))
    }

    #[inline]
    fn lent_from<'a>(&'a self, cut: &'a Cut, at: usize) -> LentList<'a> {
        let cells = self.cells.get_or_init(|| {
            cut.summaries
                .each_ref()
                .map(|summary| ListCell::with_summary(summary.clone()))
        });
        LentList {
            workers: &cut.workers[at],
            cell: &cells[at],
            facts: Some(&cut.facts[at]),
        }
    }

    /// The first call to `lent`, [`Self::reach`] or [`Self::ring`] cuts all roles in one pass.
    /// `state` must supply one answer per member in registry order. `None` excludes that member.
    /// Concurrent calls wait for initialization. Later calls skip `state`.
    pub(super) fn lent(
        &self,
        role: Role,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> LentList<'_> {
        self.lent_from(self.cut_or_init(state), place(role))
    }

    /// One entry per worker in [`Self::lent`] order. The same `state` contract applies.
    pub(super) fn reach(
        &self,
        role: Role,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> &ListReach {
        &self.cut_or_init(state).reach[place(role)]
    }

    /// Build the shared ring only on first use. A generation with no request positions needs
    /// none. [`Self::lent`] governs `state`. Only the initializer calls `before` for a ring the
    /// host kept from an earlier generation. See [`MembersRing::over`] for point reuse.
    pub(super) fn ring(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
        before: impl FnOnce() -> Option<Arc<MembersRing>>,
    ) -> &Arc<MembersRing> {
        let cut = self.cut_or_init(state);
        let laid = || {
            let lists = (0..4).map(|at| self.lent_from(cut, at));
            Arc::new(MembersRing::over(lists, before().as_deref()))
        };
        cut.ring.get_or_init(laid)
    }

    /// Check the count in every build. A short zip would silently omit workers.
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
        let workers: [Arc<[Arc<dyn Worker>]>; 4] = workers.map(Into::into);
        let summaries = workers
            .each_ref()
            .map(|pool| PoolRoutingSummary::from_workers(pool));
        Arc::new(Cut {
            workers,
            facts: facts.map(Into::into),
            reach: reach.map(ListReach::new),
            summaries,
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
