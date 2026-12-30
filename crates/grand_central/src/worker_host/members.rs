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
use smg_worker::runtime::{DecodeMembers, PoolRoutingSummary};
#[cfg(any(feature = "in-process", feature = "controller"))]
use smg_worker::UNKNOWN_MODEL_ID;
use smg_worker::{
    identity::basic::Worker,
    registry::{Generation, PublishedModelAlias},
};

#[cfg(feature = "in-process")]
use super::reach::{ListReach, Reach};
#[cfg(feature = "controller")]
use crate::engine::{
    records::{stated_rank, worker_id},
    view::MaskDigest,
};
#[cfg(feature = "in-process")]
use crate::engine::{FixedFacts, LentList, ListCell, Role};

/// The registry constructs a generation under its guard: take no lock there. With `in-process`
/// the worker crate builds role summaries without blocking, and [`Members::of`] cuts lists, facts
/// and reach before publication from row data staged on the writer thread (lazy fallback for stray
/// writes and uncarried [`Members::of_fleet`]; under `controller`, [`Generation::of_model`] and
/// carried fleets cut and seed rings, while uncarried fleets stage reach).
#[derive(Debug)]
pub struct Members {
    members: Arc<[Arc<dyn Worker>]>,
    /// One a role, over every member of the role.
    #[cfg(feature = "in-process")]
    summaries: [Option<Arc<PoolRoutingSummary>>; 4],
    #[cfg(feature = "controller")]
    staged_reach: Option<Arc<[ListReach; 4]>>,
    #[cfg(feature = "in-process")]
    model: Option<Arc<str>>,
    #[cfg(feature = "in-process")]
    by_role: OnceLock<ByRole>,
    #[cfg(feature = "controller")]
    cut_init: parking_lot::Mutex<()>,
}

/// A cut with the cells of one publication of it.
#[cfg(feature = "in-process")]
#[derive(Debug)]
struct ByRole {
    cut: Arc<Cut>,
    cells: [ListCell; 4],
    #[cfg(feature = "controller")]
    staged: bool,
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
            #[cfg(feature = "controller")]
            staged_reach: None,
            #[cfg(feature = "in-process")]
            model: None,
            #[cfg(feature = "in-process")]
            by_role: OnceLock::new(),
            #[cfg(feature = "controller")]
            cut_init: parking_lot::Mutex::new(()),
        }
    }
}

impl Generation for Members {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        let this = Self::uninitialized(members);
        #[cfg(feature = "in-process")]
        this.init_staged(None);
        this
    }

    #[cfg(feature = "in-process")]
    fn of_model(model_id: &str, members: &Arc<[Arc<dyn Worker>]>) -> Option<Self> {
        let mut this = Self::uninitialized(Arc::clone(members));
        if members.iter().any(|m| m.is_native_realtime_capable()) {
            this.model = Some(Arc::from(model_id));
        }
        this.init_staged(Some(model_id));
        Some(this)
    }

    fn of_fleet(
        members: &Arc<[Arc<dyn Worker>]>,
        _: impl FnOnce() -> Vec<PublishedModelAlias>,
    ) -> Option<Self> {
        #[cfg(feature = "controller")]
        let mut this = Self::uninitialized(Arc::clone(members));
        #[cfg(not(feature = "controller"))]
        let this = Self::uninitialized(Arc::clone(members));
        #[cfg(feature = "controller")]
        if CARRY_RINGS.with(|c| !c.borrow().strong.is_empty()) {
            this.init_staged(None);
        } else {
            this.staged_reach = staged_reach(&this.members);
        }
        Some(this)
    }

    fn again(&self) -> Self {
        #[cfg(feature = "in-process")]
        let by_role = self.by_role.get();
        Self {
            members: Arc::clone(&self.members),
            #[cfg(feature = "in-process")]
            summaries: self.summaries.clone(),
            #[cfg(feature = "controller")]
            staged_reach: by_role
                .is_none()
                .then(|| self.staged_reach.clone())
                .flatten(),
            #[cfg(feature = "in-process")]
            model: self.model.clone(),
            #[cfg(feature = "in-process")]
            by_role: by_role
                .map(|by_role| self.with_cells(Arc::clone(&by_role.cut)))
                .map_or_else(OnceLock::new, OnceLock::from),
            #[cfg(feature = "controller")]
            cut_init: parking_lot::Mutex::new(()),
        }
    }

    fn again_model(&self, _: &str) -> Option<Self> {
        None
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
    last: FxHashMap<String, Weak<MembersRing>>,
}

#[cfg(feature = "controller")]
impl CarriedRings {
    pub(super) fn find(&self, k: (usize, u64), l: &[LentList<'_>; 4]) -> Option<Arc<MembersRing>> {
        let same = |r: &&Arc<MembersRing>| r.same_workers(l);
        self.strong.get(&k)?.iter().find(same).cloned()
    }

    fn seed(&mut self, model: Option<&str>, by_role: &ByRole) {
        if self.strong.is_empty() {
            return;
        }
        let l = std::array::from_fn(|at| by_role.lent(at));
        let k = MembersRing::lists_key(&l);
        if k.0 == 0 {
            return;
        }
        let ring = self.find(k, &l).unwrap_or_else(|| {
            let mut hit = None;
            if self.weak.get_mut(&k).is_some_and(|b| {
                b.retain(|w| {
                    let Some(r) = w.upgrade() else { return false };
                    hit = hit.take().or_else(|| r.same_workers(&l).then_some(r));
                    true
                });
                b.is_empty()
            }) {
                self.weak.remove(&k);
            }
            hit.unwrap_or_else(|| {
                let prev = model.and_then(|m| self.last.get(m)).and_then(Weak::upgrade);
                let before = prev.as_ref().filter(|r| r.carry_within(k.0));
                let ring = MembersRing::carry_or_over(l, before);
                self.weak.entry(k).or_default().push(Arc::downgrade(&ring));
                ring
            })
        });
        if let Some(m) = model {
            if let Some(s) = self.last.get_mut(m) {
                *s = Arc::downgrade(&ring);
            } else {
                self.last.insert(m.to_owned(), Arc::downgrade(&ring));
            }
        }
        let _ = by_role.cut.ring.set(ring);
    }

    pub(super) fn record(&mut self, ring: &Arc<MembersRing>, add: bool, model: Option<&str>) {
        let mut kept = None;
        if add {
            let b = self.strong.entry(ring.key()).or_default();
            let same = |k: &&Arc<MembersRing>| Arc::ptr_eq(k, ring) || k.same_ring(ring);
            match b.iter().find(same) {
                Some(k) => kept = model.map(|_| Arc::downgrade(k)),
                None => b.push(Arc::clone(ring)),
            }
        }
        if let Some(m) = model {
            self.last
                .insert(m.to_owned(), kept.unwrap_or_else(|| Arc::downgrade(ring)));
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

#[cfg(all(test, feature = "controller"))]
thread_local! {
    static STAGED_REACH_MISSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CUT_PARTS_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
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
impl Staged {
    fn lookup(&self, member: &Arc<dyn Worker>) -> Option<Stated> {
        let ptr = Arc::as_ptr(member).cast::<()>();
        self.by_object
            .get(&ptr.addr())
            .filter(|(w, _)| w.strong_count() > 0 && std::ptr::eq(w.as_ptr().cast(), ptr))
            .map(|(_, s)| *s)
    }
}

#[cfg(feature = "in-process")]
fn staged_for(members: &[Arc<dyn Worker>]) -> Option<Box<[Option<Stated>]>> {
    STAGED.with(|slot| {
        let mut borrow = slot.borrow_mut();
        let staged = borrow.as_mut()?;
        let lookup = |member: &Arc<dyn Worker>| {
            let found = staged.lookup(member);
            staged.unstated += u64::from(found.is_none());
            found
        };
        Some(members.iter().map(lookup).collect())
    })
}

#[cfg(feature = "controller")]
fn rotation_name(worker: &dyn Worker, facts: FixedFacts) -> u64 {
    let id = facts.id_or(worker_id(worker));
    let rank = stated_rank(&worker.metadata().spec);
    MaskDigest::member_key(id, rank)
}

#[cfg(feature = "controller")]
fn role_engines<'a>(addrs: impl IntoIterator<Item = &'a str>) -> Option<Box<[u32]>> {
    let mut map: FxHashMap<&'a str, u32> = FxHashMap::default();
    let mut out = Vec::new();
    for addr in addrs {
        let next = map.len() as u32;
        out.push(*map.entry(addr).or_insert(next));
    }
    (map.len() < out.len()).then(|| out.into_boxed_slice())
}

#[cfg(feature = "controller")]
fn worker_engine_addr(worker: &dyn Worker) -> &str {
    let spec = &worker.metadata().spec;
    spec.dp_base_url.as_deref().unwrap_or(&spec.url)
}

#[cfg(feature = "controller")]
fn reach_with_meta(
    reach: [Vec<Reach>; 4],
    names: [Vec<u64>; 4],
    engines: [Option<Box<[u32]>>; 4],
    eager: bool,
) -> Arc<[ListReach; 4]> {
    let mut r_iter = reach.into_iter();
    let mut n_iter = names.into_iter();
    let mut e_iter = engines.into_iter();
    let arr = std::array::from_fn(|_| {
        let r = r_iter.next().unwrap_or_default();
        let n = n_iter.next().unwrap_or_default().into_boxed_slice();
        let e = e_iter.next().flatten();
        ListReach::with_meta(r, n, e, eager)
    });
    Arc::new(arr)
}

#[cfg(feature = "controller")]
fn staged_reach(members: &[Arc<dyn Worker>]) -> Option<Arc<[ListReach; 4]>> {
    if members.is_empty() {
        return None;
    }
    STAGED.with(|slot| {
        let borrow = slot.borrow();
        let staged = borrow.as_ref()?;
        let mut reach: [Vec<Reach>; 4] = Default::default();
        let mut names: [Vec<u64>; 4] = Default::default();
        let mut addrs: [Vec<&str>; 4] = Default::default();
        for member in members {
            if let Some(stated) = staged.lookup(member) {
                let at = place(Role::from(*member.worker_type()));
                reach[at].push(stated.reach);
                names[at].push(rotation_name(member.as_ref(), stated.facts));
                addrs[at].push(worker_engine_addr(member.as_ref()));
            }
        }
        let engines = addrs.map(role_engines);
        Some(reach_with_meta(reach, names, engines, true))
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
    reach: Arc<[ListReach; 4]>,
    decode_members: DecodeMembers,
    /// Indirection keeps the cell at two words while weak references retain the allocation.
    ring: OnceLock<Arc<MembersRing>>,
    pairs: pairs::PairSets,
    encode: OnceLock<Box<EncodeColumns>>,
}

#[cfg(feature = "in-process")]
struct CutParts {
    workers: [Vec<Arc<dyn Worker>>; 4],
    facts: [Vec<FixedFacts>; 4],
    reach: [Vec<Reach>; 4],
    #[cfg(feature = "controller")]
    names: [Vec<u64>; 4],
    #[cfg(feature = "controller")]
    engines: [Option<Box<[u32]>>; 4],
    decode_members: DecodeMembers,
}

#[cfg(feature = "in-process")]
impl CutParts {
    #[cfg(feature = "controller")]
    fn into_cut(
        self,
        reach_of: impl FnOnce(
            [Vec<Reach>; 4],
            [Vec<u64>; 4],
            [Option<Box<[u32]>>; 4],
        ) -> Arc<[ListReach; 4]>,
    ) -> Arc<Cut> {
        Arc::new(Cut {
            workers: self.workers.map(Into::into),
            facts: self.facts.map(Into::into),
            reach: reach_of(self.reach, self.names, self.engines),
            decode_members: self.decode_members,
            ring: OnceLock::new(),
            pairs: pairs::PairSets::default(),
            encode: OnceLock::new(),
        })
    }

    #[cfg(not(feature = "controller"))]
    fn into_cut(self, reach_of: impl FnOnce([Vec<Reach>; 4]) -> Arc<[ListReach; 4]>) -> Arc<Cut> {
        Arc::new(Cut {
            workers: self.workers.map(Into::into),
            facts: self.facts.map(Into::into),
            reach: reach_of(self.reach),
            decode_members: self.decode_members,
            ring: OnceLock::new(),
            pairs: pairs::PairSets::default(),
            encode: OnceLock::new(),
        })
    }
}

#[cfg(feature = "controller")]
enum PendingSource {
    Stated(Box<[Option<Stated>]>),
    Parts(Box<CutParts>),
}

#[cfg(feature = "controller")]
pub(super) struct PendingCut {
    source: PendingSource,
    missed: u64,
    #[cfg(debug_assertions)]
    members: usize,
}

#[cfg(feature = "controller")]
pub(super) enum StagedCut {
    Ready,
    Miss(Option<PendingCut>),
}

#[cfg(feature = "controller")]
fn reach_matches_staged(
    staged: &[ListReach; 4],
    reach: &[Vec<Reach>; 4],
    names: &[Vec<u64>; 4],
    engines: &[Option<Box<[u32]>>; 4],
) -> bool {
    (0..4).all(|at| {
        staged[at].workers() == reach[at].as_slice()
            && staged[at].names() == Some(names[at].as_slice())
            && staged[at].engines() == engines[at].as_deref()
    })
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
        #[cfg(feature = "controller")]
        let staged = self.staged_reach.as_ref().map_or_else(
            || cut.reach.iter().all(ListReach::is_staged),
            |pre| Arc::ptr_eq(pre, &cut.reach),
        );
        let cells = std::array::from_fn(|at| {
            let whole = |summary: &&Arc<PoolRoutingSummary>| summary.len() == cut.workers[at].len();
            let summary = self.summaries[at].as_ref().filter(whole).cloned();
            let decode_members = if at == place(Role::Decode) {
                cut.decode_members
            } else {
                DecodeMembers::default()
            };
            ListCell::with_members(summary, decode_members)
        });
        ByRole {
            cut,
            cells,
            #[cfg(feature = "controller")]
            staged,
        }
    }

    #[cfg(all(feature = "controller", debug_assertions))]
    fn members_addr(&self) -> usize {
        Arc::as_ptr(&self.members).cast::<()>().addr()
    }

    #[cfg(feature = "controller")]
    #[cfg_attr(
        not(test),
        expect(clippy::unused_self, reason = "test miss counter checks members")
    )]
    fn lazy_reach(
        &self,
        reach: [Vec<Reach>; 4],
        names: [Vec<u64>; 4],
        engines: [Option<Box<[u32]>>; 4],
    ) -> Arc<[ListReach; 4]> {
        #[cfg(test)]
        if !self.members.is_empty() {
            STAGED_REACH_MISSES.with(|n| n.set(n.get() + 1));
        }
        reach_with_meta(reach, names, engines, false)
    }

    #[inline]
    fn by_role_or_init(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> &ByRole {
        if let Some(by_role) = self.by_role.get() {
            return by_role;
        }
        self.by_role_init_slow(state)
    }

    #[cold]
    #[inline(never)]
    fn by_role_init_slow(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> Box<[Option<Stated>]>,
    ) -> &ByRole {
        #[cfg(feature = "controller")]
        let _init = self.cut_init.lock();
        self.by_role.get_or_init(|| {
            let parts = self.cut_parts(&state(&self.members));
            #[cfg(feature = "controller")]
            let cut = parts.into_cut(|reach, names, engines| {
                self.staged_reach
                    .as_ref()
                    .filter(|pre| reach_matches_staged(pre, &reach, &names, &engines))
                    .map_or_else(|| self.lazy_reach(reach, names, engines), Arc::clone)
            });
            #[cfg(not(feature = "controller"))]
            let cut = parts.into_cut(|reach| Arc::new(reach.map(ListReach::new)));
            self.with_cells(cut)
        })
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(super) fn is_staged_cut(&self) -> bool {
        self.by_role.get().is_some_and(|by_role| by_role.staged)
    }

    #[cfg(feature = "controller")]
    pub(super) fn try_cut_staged(
        &self,
        state: impl FnOnce(&[Arc<dyn Worker>]) -> (Box<[Option<Stated>]>, u64),
        on_commit: impl FnOnce(u64),
    ) -> StagedCut {
        let staged_status = |by_role: &ByRole| {
            if by_role.staged {
                StagedCut::Ready
            } else {
                StagedCut::Miss(None)
            }
        };
        if let Some(by_role) = self.by_role.get() {
            return staged_status(by_role);
        }
        if self.members.is_empty() {
            return StagedCut::Ready;
        }
        let Some(staged) = self.staged_reach.as_ref() else {
            return StagedCut::Miss(None);
        };
        let (built, missed, by_role) = {
            let _init = self.cut_init.lock();
            if let Some(by_role) = self.by_role.get() {
                return staged_status(by_role);
            }
            let (stated, missed) = state(&self.members);
            assert_eq!(stated.len(), self.members.len(), "one answer a member");
            let staged_total: usize = staged.iter().map(ListReach::worker_count).sum();
            let present = usize::try_from(missed)
                .ok()
                .and_then(|missed| self.members.len().checked_sub(missed));
            debug_assert_eq!(
                Some(stated.iter().filter(|entry| entry.is_some()).count()),
                present,
                "missed must count None entries in stated"
            );
            if present != Some(staged_total) {
                return StagedCut::Miss(Some(PendingCut {
                    source: PendingSource::Stated(stated),
                    missed,
                    #[cfg(debug_assertions)]
                    members: self.members_addr(),
                }));
            }
            let parts = self.cut_parts(&stated);
            if !reach_matches_staged(staged, &parts.reach, &parts.names, &parts.engines) {
                return StagedCut::Miss(Some(PendingCut {
                    source: PendingSource::Parts(Box::new(parts)),
                    missed,
                    #[cfg(debug_assertions)]
                    members: self.members_addr(),
                }));
            }
            let mut built = false;
            let by_role = self.by_role.get_or_init(|| {
                built = true;
                self.with_cells(parts.into_cut(|_, _, _| Arc::clone(staged)))
            });
            (built, missed, by_role)
        };
        debug_assert!(built, "cut_init serializes by_role initialization");
        if built {
            on_commit(missed);
            return StagedCut::Ready;
        }
        staged_status(by_role)
    }

    /// Only for a `PendingCut` this generation's own `try_cut_staged` returned: one from another
    /// generation would lend workers this one does not hold.
    #[cfg(feature = "controller")]
    pub(super) fn commit_fallback_cut(&self, pending: PendingCut, on_commit: impl FnOnce(u64)) {
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            pending.members,
            self.members_addr(),
            "PendingCut must match the generation that built it"
        );
        if self.by_role.get().is_some() {
            return;
        }
        let mut built = false;
        {
            let _init = self.cut_init.lock();
            if self.by_role.get().is_some() {
                return;
            }
            let _ = self.by_role.get_or_init(|| {
                built = true;
                let parts = match pending.source {
                    PendingSource::Stated(stated) => self.cut_parts(&stated),
                    PendingSource::Parts(parts) => *parts,
                };
                self.with_cells(
                    parts.into_cut(|reach, names, engines| self.lazy_reach(reach, names, engines)),
                )
            });
        }
        if built {
            on_commit(pending.missed);
        }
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

    fn init_staged(&self, model: Option<&str>) {
        if let Some(stated) = staged_for(&self.members) {
            let parts = self.cut_parts(&stated);
            #[cfg(feature = "controller")]
            let cut = parts
                .into_cut(|reach, names, engines| reach_with_meta(reach, names, engines, true));
            #[cfg(not(feature = "controller"))]
            let cut = parts.into_cut(|reach| Arc::new(reach.map(ListReach::new)));
            let by_role = self.with_cells(cut);
            #[cfg(not(feature = "controller"))]
            let _ = model;
            #[cfg(feature = "controller")]
            if model != Some(UNKNOWN_MODEL_ID) {
                // The `unknown` index entry: `generation_of` sends its decisions to the fleet ring.
                CARRY_RINGS.with(|c| c.borrow_mut().seed(model, &by_role));
            }
            let _ = self.by_role.set(by_role);
        }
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
        let f = || build(std::array::from_fn(|i| r.lent(i)));
        r.cut.ring.get_or_init(f)
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn lent_if_cut(&self, role: Role) -> Option<LentList<'_>> {
        self.by_role.get().map(|by_role| by_role.lent(place(role)))
    }

    #[cfg(test)]
    pub(crate) fn is_cut(&self) -> bool {
        self.by_role.get().is_some()
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn ring_weak(&self) -> Option<Weak<MembersRing>> {
        Some(Arc::downgrade(self.by_role.get()?.cut.ring.get()?))
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn take_ring_counts() -> [usize; 3] {
        ring::take_ring_counts()
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn take_staged_reach_misses() -> usize {
        STAGED_REACH_MISSES.with(|n| n.replace(0))
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn take_cut_parts_calls() -> usize {
        CUT_PARTS_CALLS.with(|n| n.replace(0))
    }

    /// Check the count in every build. A short zip would silently omit workers.
    fn cut_parts(&self, stated: &[Option<Stated>]) -> CutParts {
        #[cfg(all(test, feature = "controller"))]
        CUT_PARTS_CALLS.with(|n| n.set(n.get() + 1));
        assert_eq!(stated.len(), self.members.len(), "one answer a member");
        let mut workers: [Vec<Arc<dyn Worker>>; 4] = Default::default();
        let mut facts_out: [Vec<FixedFacts>; 4] = Default::default();
        let mut reach: [Vec<Reach>; 4] = Default::default();
        #[cfg(feature = "controller")]
        let mut names: [Vec<u64>; 4] = Default::default();
        #[cfg(feature = "controller")]
        let mut addrs: [Vec<&str>; 4] = Default::default();
        let mut decode_members = DecodeMembers::default();
        for (member, stated) in self.members.iter().zip(stated) {
            let Some(stated) = stated else {
                continue;
            };
            let at = place(Role::from(*member.worker_type()));
            if at == place(Role::Decode) {
                decode_members.add_worker(member.as_ref());
            }
            let mut facts = stated.facts;
            if facts.demands.support.native_realtime
                && self.model.as_deref().is_some_and(|model| {
                    !worker_supports_native_realtime_model(member.as_ref(), model)
                })
            {
                facts.demands.support.native_realtime = false;
            }
            #[cfg(feature = "controller")]
            {
                names[at].push(rotation_name(member.as_ref(), facts));
                addrs[at].push(worker_engine_addr(member.as_ref()));
            }
            workers[at].push(Arc::clone(member));
            facts_out[at].push(facts);
            reach[at].push(stated.reach);
        }
        #[cfg(feature = "controller")]
        let engines = addrs.map(role_engines);
        CutParts {
            workers,
            facts: facts_out,
            reach,
            #[cfg(feature = "controller")]
            names,
            #[cfg(feature = "controller")]
            engines,
            decode_members,
        }
    }
}

#[cfg(feature = "in-process")]
fn worker_supports_native_realtime_model(worker: &dyn Worker, model_id: &str) -> bool {
    let Some(caps) = worker.native_realtime_capabilities() else {
        return false;
    };
    if model_id == UNKNOWN_MODEL_ID {
        return true;
    }
    let mut has_cards = false;
    let mut exact = None;
    let mut first_alias = None;
    worker.any_model(&mut |card| {
        has_cards = true;
        if card.id == model_id {
            exact = Some(card.id == caps.model_id);
            return true;
        }
        if first_alias.is_none() && card.aliases.iter().any(|a| a == model_id) {
            first_alias = Some(card.id == caps.model_id);
        }
        false
    });
    if has_cards {
        exact.or(first_alias).unwrap_or(false)
    } else {
        caps.model_id == model_id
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
