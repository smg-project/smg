#[cfg(feature = "in-process")]
use std::cell::RefCell;
use std::sync::Arc;
#[cfg(feature = "in-process")]
use std::sync::{
    atomic::{AtomicU64, Ordering},
    OnceLock, Weak,
};

#[cfg(feature = "in-process")]
use rustc_hash::FxHashMap;
#[cfg(feature = "in-process")]
use smg_worker::runtime::PoolRoutingSummary;
#[cfg(feature = "controller")]
use smg_worker::UNKNOWN_MODEL_ID;
use smg_worker::{
    identity::basic::Worker,
    registry::{Generation, PublishedModelAlias},
};

#[cfg(feature = "in-process")]
use super::reach::{ListReach, Reach};
#[cfg(feature = "in-process")]
use crate::engine::{FixedFacts, LentList, ListCell, Role};

/// The registry constructs a generation under its guard: take no lock there. With `in-process`
/// the worker crate builds role summaries without blocking, and [`Members::of`] cuts lists, facts
/// and reach before publication from row data staged on the writer thread (lazy fallback for stray
/// writes and uncarried [`Members::of_fleet`]; under `controller` staged carry rings also cut
/// [`Members::of_fleet`] and seed rings). [`Generation::again`] shares summaries and cut.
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

impl Members {
    fn uninitialized(members: Arc<[Arc<dyn Worker>]>) -> Self {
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
}

impl Generation for Members {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        let this = Self::uninitialized(members);
        #[cfg(feature = "in-process")]
        if let Some(stated) = staged_for(&this.members) {
            this.init_staged(&stated, false);
        }
        this
    }

    fn of_fleet(
        members: &Arc<[Arc<dyn Worker>]>,
        _: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Option<Self> {
        let this = Self::uninitialized(Arc::clone(members));
        #[cfg(feature = "controller")]
        if CARRY_RINGS.with(|c| !c.borrow().strong.is_empty()) {
            if let Some(stated) = staged_for(&this.members) {
                this.init_staged(&stated, true);
            }
        }
        Some(this)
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

    fn again_fleet(&self, _: impl FnOnce() -> Vec<PublishedModelAlias>) -> Option<Self> {
        None
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.members
    }
}

#[cfg(feature = "in-process")]
#[derive(Default)]
pub(super) struct Staged {
    pub(super) by_object: FxHashMap<usize, (Weak<dyn Worker>, Stated)>,
    unstated: u64,
}

#[cfg(feature = "controller")]
#[derive(Default)]
pub(super) struct CarriedRings {
    pub(super) strong: FxHashMap<(usize, u64), Vec<Arc<MembersRing>>>,
    weak: FxHashMap<(usize, u64), Vec<Weak<MembersRing>>>,
    last: Option<Weak<MembersRing>>,
}

#[cfg(feature = "controller")]
impl CarriedRings {
    pub(super) fn find(
        &mut self,
        key: (usize, u64),
        lists: &[LentList<'_>; 4],
    ) -> Option<Arc<MembersRing>> {
        let same = |r: &&Arc<MembersRing>| r.same_workers(lists);
        if let Some(hit) = self.strong.get(&key).and_then(|b| b.iter().find(same)) {
            return Some(Arc::clone(hit));
        }
        let bucket = self.weak.get_mut(&key)?;
        let mut hit = None;
        bucket.retain(|w| {
            let Some(r) = w.upgrade() else { return false };
            hit = hit.take().or_else(|| r.same_workers(lists).then_some(r));
            true
        });
        if bucket.is_empty() {
            self.weak.remove(&key);
        }
        hit
    }

    pub(super) fn insert(&mut self, ring: Arc<MembersRing>) {
        let b = self.strong.entry(ring.key()).or_default();
        let same = |k: &Arc<MembersRing>| Arc::ptr_eq(k, &ring) || k.same_ring(&ring);
        if !b.iter().any(same) {
            b.push(ring);
        }
    }

    pub(super) fn stage(self) -> CarryRingsGuard {
        CarryRingsGuard(CARRY_RINGS.with(|c| c.replace(self)))
    }
}

#[cfg(feature = "controller")]
thread_local! {
    static CARRY_RINGS: RefCell<CarriedRings> = RefCell::new(CarriedRings::default());
}

#[cfg(feature = "controller")]
pub(super) struct CarryRingsGuard(CarriedRings);

#[cfg(feature = "controller")]
impl Drop for CarryRingsGuard {
    fn drop(&mut self) {
        CARRY_RINGS.with(|c| c.replace(std::mem::take(&mut self.0)));
    }
}

#[cfg(feature = "in-process")]
thread_local! {
    static STAGED: RefCell<Option<Staged>> = const { RefCell::new(None) };
}

#[cfg(feature = "in-process")]
pub(super) struct StagedGuard<'a>(
    parking_lot::MutexGuard<'a, Staged>,
    &'a AtomicU64,
    Option<Staged>,
);

#[cfg(feature = "in-process")]
pub(super) fn enter_staged<'a>(
    staged: &'a parking_lot::Mutex<Staged>,
    unstated: &'a AtomicU64,
    remove: Option<usize>,
    insert: Option<(&Arc<dyn Worker>, Stated)>,
) -> StagedGuard<'a> {
    let mut guard = staged.lock();
    if let Some(ptr) = remove {
        guard.by_object.remove(&ptr);
    }
    if let Some((object, stated)) = insert {
        let key = Arc::as_ptr(object).cast::<()>().addr();
        guard
            .by_object
            .insert(key, (Arc::downgrade(object), stated));
    }
    let prev = STAGED.with(|s| s.replace(Some(std::mem::take(&mut *guard))));
    StagedGuard(guard, unstated, prev)
}

#[cfg(feature = "in-process")]
impl Drop for StagedGuard<'_> {
    fn drop(&mut self) {
        if let Some(mut ret) = STAGED.with(|s| s.replace(self.2.take())) {
            let missed = std::mem::take(&mut ret.unstated);
            *self.0 = ret;
            if missed > 0 {
                self.1.fetch_add(missed, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(feature = "in-process")]
fn staged_for(members: &[Arc<dyn Worker>]) -> Option<Box<[Option<Stated>]>> {
    STAGED.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let staged = borrow.as_mut()?;
        let lookup = |member: &Arc<dyn Worker>| {
            let ptr = Arc::as_ptr(member).cast::<()>();
            let found = staged
                .by_object
                .get(&ptr.addr())
                .filter(|(w, _)| w.strong_count() > 0 && std::ptr::eq(w.as_ptr().cast(), ptr))
                .map(|(_, s)| *s);
            staged.unstated += u64::from(found.is_none());
            found
        };
        Some(members.iter().map(lookup).collect())
    })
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

    fn init_staged(&self, stated: &[Option<Stated>], fleet: bool) {
        let by_role = self.with_cells(self.cut(stated));
        #[cfg(not(feature = "controller"))]
        let _ = fleet;
        #[cfg(feature = "controller")]
        CARRY_RINGS.with(|slot| {
            let carry = &mut *slot.borrow_mut();
            if carry.strong.is_empty() {
                return;
            }
            let lists = std::array::from_fn(|at| by_role.lent(at));
            let key = MembersRing::lists_key(&lists);
            if key.0 == 0 {
                return;
            }
            let untagged = |w: &Arc<dyn Worker>| {
                w.model_id() == UNKNOWN_MODEL_ID
                    && w.metadata().is_wildcard()
                    && !w.any_model(&mut |_| true)
            };
            let ring = match carry.find(key, &lists) {
                Some(hit) => hit,
                None if !fleet && self.members.iter().all(untagged) => {
                    // The `unknown` index entry: `generation_of` sends its decisions to the fleet ring.
                    return;
                }
                None => {
                    let prev = carry.last.as_ref().and_then(Weak::upgrade);
                    let before = prev.as_ref().filter(|r| r.carry_within(key.0));
                    let ring = MembersRing::carry_or_over(lists, before);
                    let weak = Arc::downgrade(&ring);
                    carry.weak.entry(key).or_default().push(Weak::clone(&weak));
                    carry.last = Some(weak);
                    ring
                }
            };
            let _ = by_role.cut.ring.set(ring);
        });
        let _ = self.by_role.set(by_role);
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

    #[cfg(feature = "controller")]
    pub(super) fn warm_ring(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
        build: impl FnOnce([LentList<'_>; 4]) -> Arc<MembersRing>,
    ) -> &Arc<MembersRing> {
        let r = self.by_role_or_init(state);
        r.cut
            .ring
            .get_or_init(|| build(std::array::from_fn(|i| r.lent(i))))
    }

    #[cfg(test)]
    pub(super) fn is_cut(&self) -> bool {
        self.by_role.get().is_some()
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn ring_weak(&self) -> Option<Weak<MembersRing>> {
        Some(Arc::downgrade(self.by_role.get()?.cut.ring.get()?))
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn has_ring(&self) -> bool {
        self.by_role.get().and_then(|r| r.cut.ring.get()).is_some()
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
#[cfg(all(test, feature = "controller"))]
pub(super) use ring::take_ring_counts;
#[cfg(feature = "in-process")]
pub(crate) use ring::MembersRing;

#[cfg(test)]
#[path = "../../tests/unit/worker_host/members/tests/mod.rs"]
mod tests;
