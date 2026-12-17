//! Registry generations and the lists a host lends to the in-process engine.

use std::sync::Arc;
#[cfg(feature = "in-process")]
use std::{array, mem, sync::OnceLock};

use smg_worker::{identity::basic::Worker, registry::Generation};

#[cfg(feature = "in-process")]
use super::reach::{ListReach, Reach};
#[cfg(feature = "in-process")]
use crate::engine::{FixedFacts, LentList, PublishedList, Role};

/// A registry generation's members and, with `in-process`, the lists a host lends the engine.
/// The registry constructs it under its guard. Read no member and take no lock there.
/// With `in-process`, defer cutting role lists, facts and reach until first use. Each list
/// keeps its own cell for the generation's lifetime. Membership changes publish a new
/// generation with empty cells.
#[derive(Debug)]
pub struct Members {
    members: Arc<[Arc<dyn Worker>]>,
    /// One set of prefill and decode pair classes per pairing mode.
    #[cfg(feature = "in-process")]
    pairs: pairs::PairSets,
    /// Derived on first use for decisions over the encoder and prefill lists.
    #[cfg(feature = "in-process")]
    encode: OnceLock<EncodeColumns>,
    #[cfg(feature = "in-process")]
    by_role: OnceLock<Cut>,
}

impl Generation for Members {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self {
            members,
            #[cfg(feature = "in-process")]
            pairs: pairs::PairSets::default(),
            #[cfg(feature = "in-process")]
            encode: OnceLock::new(),
            #[cfg(feature = "in-process")]
            by_role: OnceLock::new(),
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

/// Workers, facts and reach must align at each position within a role.
#[cfg(feature = "in-process")]
#[derive(Debug)]
struct Cut {
    lists: [PublishedList; 4],
    reach: [ListReach; 4],
    /// Indirection keeps the cell at two words while weak references retain the allocation.
    /// The host can keep the ring for reuse past this generation.
    ring: OnceLock<Arc<MembersRing>>,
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
    /// The first call to `lent`, [`Self::reach`] or [`Self::ring`] cuts all roles in one pass.
    /// `state` must supply one answer per member in registry order. `None` excludes that member.
    /// Concurrent calls wait for initialization. Later calls skip `state`.
    pub(super) fn lent(
        &self,
        role: Role,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> LentList<'_> {
        let cut = || self.cut(&state(&self.members));
        self.by_role.get_or_init(cut).lists[place(role)].lent()
    }

    /// One entry per worker in [`Self::lent`] order. The same `state` contract applies.
    pub(super) fn reach(
        &self,
        role: Role,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> &ListReach {
        let cut = || self.cut(&state(&self.members));
        &self.by_role.get_or_init(cut).reach[place(role)]
    }

    /// Build the shared ring only on first use. A generation with no request positions needs
    /// none. [`Self::lent`] governs `state`. Only the initializer calls `before` for a ring the
    /// host kept from an earlier generation. See [`MembersRing::over`] for point reuse.
    pub(super) fn ring(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
        before: impl FnOnce() -> Option<Arc<MembersRing>>,
    ) -> &Arc<MembersRing> {
        let cut = || self.cut(&state(&self.members));
        let cut = self.by_role.get_or_init(cut);
        let laid = || {
            let lists = cut.lists.iter().map(PublishedList::lent);
            Arc::new(MembersRing::over(lists, before().as_deref()))
        };
        cut.ring.get_or_init(laid)
    }

    /// Check the count in every build. A short zip would silently omit workers.
    fn cut(&self, stated: &[Option<Stated>]) -> Cut {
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
        Cut {
            lists: array::from_fn(|at| {
                let (workers, facts) = (mem::take(&mut workers[at]), mem::take(&mut facts[at]));
                PublishedList::stating(workers.into(), facts.into())
            }),
            reach: reach.map(ListReach::new),
            ring: OnceLock::new(),
        }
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
