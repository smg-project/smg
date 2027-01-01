//! The store's published world for one membership: never changed once published, so read through no
//! lock, and it names workers by id alone.

use std::{mem, sync::Arc, time::Instant};

use rustc_hash::FxHashMap;
#[cfg(feature = "controller")]
use rustc_hash::FxHashSet;
#[cfg(any(feature = "in-process", feature = "worker-host"))]
use smg_worker::UNKNOWN_MODEL_ID;
#[cfg(not(any(feature = "in-process", feature = "worker-host")))]
const UNKNOWN_MODEL_ID: &str = "unknown";

#[cfg(feature = "in-process")]
use crate::engine::in_process::Loaded;
#[cfg(feature = "controller")]
use crate::engine::CacheIndexes;
use crate::{
    document::spec::AppliedSpec,
    engine::view::WorkerId,
    store::{applied::Applied, workers::WorkerFacts, GatewayId, StaleGeneration},
};

#[cfg(test)]
#[path = "../../tests/unit/store/snapshot/tests/mod.rs"]
mod tests;

pub(super) fn micros(origin: Instant, at: Instant) -> u64 {
    u64::try_from(at.saturating_duration_since(origin).as_micros()).unwrap_or(u64::MAX)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VetoEnds {
    until: Instant,
    hold: Option<Instant>,
}

impl VetoEnds {
    fn new(until: Instant, hold: Option<Instant>) -> Self {
        Self {
            until,
            hold: hold.map(|hold| hold.min(until)),
        }
    }

    fn held_at(self, now: Instant) -> bool {
        self.hold.is_some_and(|hold| hold > now)
    }

    #[inline]
    fn standing(self, place: u32, now: Instant) -> Option<StandingVeto> {
        (self.until > now).then(|| StandingVeto {
            place,
            held: self.held_at(now),
        })
    }
}

const _: () =
    assert!(size_of::<(WorkerId, VetoEnds)>() <= 40 && size_of::<(u32, VetoEnds)>() <= 40);

/// Never empty; shared by every world until that gateway's next write.
#[derive(Clone, Debug)]
struct GatewayRun {
    gateway: GatewayId,
    vetoes: Arc<[(WorkerId, VetoEnds)]>,
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GatewayVetoes<'a> {
    run: Option<&'a Arc<[(WorkerId, VetoEnds)]>>,
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StandingVeto {
    pub(crate) place: u32,
    pub(crate) held: bool,
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
const SEARCHED: usize = 16;

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
impl<'a> GatewayVetoes<'a> {
    fn vetoes(self) -> &'a [(WorkerId, VetoEnds)] {
        self.run.map_or(&[], |run| &run[..])
    }

    pub(crate) fn standing_among(
        self,
        listed: &'a [(WorkerId, u32)],
        now: Instant,
    ) -> StandingAmong<'a> {
        StandingAmong {
            vetoes: self.vetoes(),
            listed,
            now,
        }
    }
}

/// A published run is never written in place, so while held its allocation's address is not reused
/// and identifies the run ([`GatewayVetoes::address`]).
#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) struct PinnedRun(Arc<[(WorkerId, VetoEnds)]>);

#[cfg(feature = "controller")]
impl PinnedRun {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}

#[cfg(feature = "controller")]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Kept(Box<[(u32, VetoEnds)]>);

#[cfg(feature = "controller")]
impl Kept {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn standing(&self, now: Instant) -> impl Iterator<Item = StandingVeto> + '_ {
        let kept = self.0.iter();
        kept.filter_map(move |&(place, ends)| ends.standing(place, now))
    }
}

#[cfg(feature = "controller")]
impl GatewayVetoes<'_> {
    pub(crate) fn is_none(self) -> bool {
        self.run.is_none()
    }

    pub(crate) fn len(self) -> usize {
        self.vetoes().len()
    }

    /// The address of this publication's run, 0 where the gateway holds no veto. It names the run
    /// while something holds it ([`PinnedRun`]); it reads one word and moves no count.
    pub(crate) fn address(self) -> usize {
        self.run.map_or(0, |run| Arc::as_ptr(run).addr())
    }

    pub(crate) fn pinned(self) -> Option<PinnedRun> {
        self.run.map(|run| PinnedRun(Arc::clone(run)))
    }

    /// Read at an instant it equals the subset of what `standing_among` hands that `takes` keeps,
    /// only while the run and the list's ids are the ones joined.
    pub(crate) fn kept_among(
        self,
        listed: &[(WorkerId, u32)],
        takes: impl Fn(u32) -> bool,
    ) -> Kept {
        let mut kept = Vec::new();
        let handed = |ends: &VetoEnds, place| takes(place).then_some((place, *ends));
        let each = |(), veto| kept.push(veto);
        StandingAmong::joined(self.vetoes(), listed, handed, (), each);
        kept.sort_unstable_by_key(|&(place, _)| place);
        Kept(kept.into())
    }
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
#[derive(Debug)]
pub(crate) struct StandingAmong<'a> {
    vetoes: &'a [(WorkerId, VetoEnds)],
    listed: &'a [(WorkerId, u32)],
    now: Instant,
}

#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
impl StandingAmong<'_> {
    fn place_of(listed: &[(WorkerId, u32)], veto: &(WorkerId, VetoEnds)) -> Option<u32> {
        let at = listed.binary_search_by_key(&veto.0, |&(id, _)| id).ok()?;
        Some(listed.get(at)?.1)
    }

    fn sought(&self, veto: &(WorkerId, VetoEnds)) -> Option<StandingVeto> {
        let place = Self::place_of(self.listed, veto)?;
        veto.1.standing(place, self.now)
    }

    /// Out of line, so a read of no veto pays one test and no call.
    #[inline(never)]
    fn joined<T, A>(
        vetoes: &[(WorkerId, VetoEnds)],
        listed: &[(WorkerId, u32)],
        handed: impl Fn(&VetoEnds, u32) -> Option<T>,
        init: A,
        mut each: impl FnMut(A, T) -> A,
    ) -> A {
        if listed.len() >= SEARCHED.saturating_mul(vetoes.len()) {
            let sought = vetoes.iter();
            let sought = sought.filter_map(|veto| handed(&veto.1, Self::place_of(listed, veto)?));
            return sought.fold(init, each);
        }
        let mut left = listed.iter();
        let Some(&(mut next, mut place)) = left.next() else {
            return init;
        };
        let mut read = init;
        for veto in vetoes {
            let id = veto.0;
            if id < next {
                continue;
            }
            if id > next {
                let Some(&found) = left.find(|&&(listed, _)| listed >= id) else {
                    break;
                };
                (next, place) = found;
                if id != next {
                    continue;
                }
            }
            if let Some(handed) = handed(&veto.1, place) {
                read = each(read, handed);
            }
        }
        read
    }
}

impl Iterator for StandingAmong<'_> {
    type Item = StandingVeto;

    fn next(&mut self) -> Option<StandingVeto> {
        let mut vetoes = self.vetoes.iter();
        let next = vetoes.find_map(|veto| self.sought(veto));
        self.vetoes = vetoes.as_slice();
        next
    }

    #[inline]
    fn fold<A, F: FnMut(A, StandingVeto) -> A>(self, init: A, each: F) -> A {
        if self.vetoes.is_empty() {
            return init;
        }
        let now = self.now;
        let standing = |ends: &VetoEnds, place| ends.standing(place, now);
        Self::joined(self.vetoes, self.listed, standing, init, each)
    }
}

const WALKED_RUNS: usize = 160;

const STRIDE: usize = 4;

fn run_of(runs: &[GatewayRun], gateway: GatewayId) -> Option<&GatewayRun> {
    if runs.len() > WALKED_RUNS {
        let at = runs
            .binary_search_by_key(&gateway, |run| run.gateway)
            .ok()?;
        return runs.get(at);
    }
    let (first, rest) = runs.split_first()?;
    if gateway <= first.gateway {
        return (gateway == first.gateway).then_some(first);
    }
    let (last, between) = rest.split_last()?;
    if gateway >= last.gateway {
        return (gateway == last.gateway).then_some(last);
    }
    let middle = between.get(between.len() / 2)?;
    let run = if gateway < middle.gateway {
        let mut from = 0;
        while between
            .get(from + STRIDE - 1)
            .is_some_and(|run| run.gateway < gateway)
        {
            from += STRIDE;
        }
        between
            .get(from..)?
            .iter()
            .find(|run| run.gateway >= gateway)
    } else {
        let mut to = between.len();
        while to >= STRIDE
            && between
                .get(to - STRIDE)
                .is_some_and(|run| run.gateway > gateway)
        {
            to -= STRIDE;
        }
        between
            .get(..to)?
            .iter()
            .rev()
            .find(|run| run.gateway <= gateway)
    };
    run.filter(|run| run.gateway == gateway)
}

#[derive(Debug, Default)]
struct Vetoes {
    by_gateway: FxHashMap<GatewayId, Arc<[(WorkerId, VetoEnds)]>>,
}

impl Vetoes {
    fn with(&self, gateway: GatewayId, id: WorkerId, ends: Option<VetoEnds>) -> Option<Self> {
        let mut list: Vec<(WorkerId, VetoEnds)> = self
            .by_gateway
            .get(&gateway)
            .map(|list| list.to_vec())
            .unwrap_or_default();
        match (list.binary_search_by_key(&id, |&(worker, _)| worker), ends) {
            (Ok(at), Some(ends)) if list[at].1 == ends => return None,
            (Ok(at), Some(ends)) => list[at].1 = ends,
            (Ok(at), None) => {
                list.remove(at);
            }
            (Err(at), Some(ends)) => list.insert(at, (id, ends)),
            (Err(_), None) => return None,
        }
        let mut by_gateway = self.by_gateway.clone();
        if list.is_empty() {
            by_gateway.remove(&gateway);
        } else {
            by_gateway.insert(gateway, list.into());
        }
        Some(Self { by_gateway })
    }

    fn without(&self, id: WorkerId, at: Instant) -> Option<Self> {
        let stays = |&(worker, ends): &(WorkerId, VetoEnds)| worker != id && ends.until > at;
        if self.by_gateway.values().all(|list| list.iter().all(stays)) {
            return None;
        }
        let mut by_gateway = FxHashMap::default();
        for (gateway, list) in &self.by_gateway {
            if list.iter().all(stays) {
                by_gateway.insert(*gateway, Arc::clone(list));
                continue;
            }
            let kept: Vec<(WorkerId, VetoEnds)> = list.iter().copied().filter(stays).collect();
            if !kept.is_empty() {
                by_gateway.insert(*gateway, kept.into());
            }
        }
        Some(Self { by_gateway })
    }

    fn of_members(&self, members: &[WorkerId]) -> Option<Self> {
        fn kept<'a>(
            list: &'a [(WorkerId, VetoEnds)],
            members: &'a [WorkerId],
        ) -> impl Iterator<Item = (WorkerId, VetoEnds)> + 'a {
            let mut at = 0;
            list.iter().copied().filter(move |&(id, _)| {
                at = seek(members, at, id, |&member| member);
                members.get(at) == Some(&id)
            })
        }
        let whole = |list: &Arc<[(WorkerId, VetoEnds)]>| kept(list, members).count() == list.len();
        if self.by_gateway.values().all(whole) {
            return None;
        }
        let mut by_gateway = FxHashMap::default();
        for (gateway, list) in &self.by_gateway {
            if whole(list) {
                by_gateway.insert(*gateway, Arc::clone(list));
                continue;
            }
            let kept: Vec<(WorkerId, VetoEnds)> = kept(list, members).collect();
            if !kept.is_empty() {
                by_gateway.insert(*gateway, kept.into());
            }
        }
        Some(Self { by_gateway })
    }
}

/// Everything the store publishes together, as one publication left it.
pub struct StoreSnapshot {
    origin: Instant,
    #[cfg(feature = "controller")]
    members: Arc<FxHashSet<WorkerId>>,
    #[cfg(feature = "controller")]
    pub(crate) members_epoch: u64,
    vetoes: Arc<[GatewayRun]>,
    spec: Arc<Applied>,
    /// The served decider reads this with the world, before following the pointer to the
    /// generation.
    #[cfg(feature = "controller")]
    samples_decisions: bool,
    #[cfg(feature = "controller")]
    copies: Option<Arc<StoreSnapshot>>,
}

impl std::fmt::Debug for StoreSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreSnapshot").finish_non_exhaustive()
    }
}

#[cfg(all(test, feature = "controller"))]
thread_local!(pub(crate) static LISTS_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) });

impl StoreSnapshot {
    /// A reader that saw a generation never sees a lower one; the engine is lent under a borrow of
    /// the world, never an owned world whose shared count a deciding thread would write.
    pub fn spec(&self) -> &AppliedSpec {
        &self.spec
    }

    pub(crate) fn applied(&self) -> &Applied {
        &self.spec
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(any(feature = "controller", test)),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn front(&self) -> Loaded<'_, '_> {
        self.spec.front()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn samples_decisions(&self) -> bool {
        self.samples_decisions
    }

    #[cfg(feature = "controller")]
    pub(crate) fn copies_world(&self) -> Option<&StoreSnapshot> {
        self.copies.as_deref()
    }

    pub(crate) fn each_world(&self, mut f: impl FnMut(&StoreSnapshot)) {
        f(self);
        #[cfg(feature = "controller")]
        if let Some(copies) = self.copies_world() {
            f(copies);
        }
    }

    /// `at` in the store's clock: microseconds since the store's origin.
    pub fn micros(&self, at: Instant) -> u64 {
        micros(self.origin, at)
    }

    /// A worker this world does not list must be asked of the store
    /// ([`MemoryStore::lists`](crate::store::MemoryStore::lists)).
    #[cfg(feature = "controller")]
    pub(crate) fn lists(&self, id: WorkerId) -> bool {
        #[cfg(test)]
        LISTS_LOOKUPS.with(|n| n.set(n.get() + 1));
        self.members.contains(&id)
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's decision over worker lists reads its gateway's vetoes here"
        )
    )]
    pub(crate) fn gateway_vetoes(&self, gateway: GatewayId) -> GatewayVetoes<'_> {
        GatewayVetoes {
            run: run_of(&self.vetoes, gateway).map(|run| &run.vetoes),
        }
    }
}

fn cardless_model(facts: &WorkerFacts) -> &str {
    facts
        .labels
        .get("model_id")
        .map_or(UNKNOWN_MODEL_ID, String::as_str)
}

/// Moves the left model names out of `old`, which its writer must not read again.
pub(super) fn left_models(old: &mut WorkerFacts, new: &WorkerFacts) -> Vec<String> {
    let moved = old.role != new.role;
    let new_cardless = new.models.is_empty().then(|| cardless_model(new));
    let kept_in_new = |model: &str| match new_cardless {
        Some(new_m) => new_m == model,
        None => new.models.iter().any(|m| m == model),
    };
    if old.models.is_empty() {
        let old_m = cardless_model(old);
        return (!moved && kept_in_new(old_m))
            .then(Vec::new)
            .unwrap_or_else(|| vec![old_m.to_owned()]);
    }
    old.models
        .extract_if(.., |model| moved || !kept_in_new(model))
        .collect()
}

/// The store shows each world a write hands back under this same lock, so worlds reach the deciders
/// in the order they were made.
pub(super) struct Writer {
    origin: Instant,
    #[cfg(feature = "controller")]
    members: Arc<FxHashSet<WorkerId>>,
    #[cfg(feature = "controller")]
    members_epoch: u64,
    /// Replaced worlds a reader still held ([`Self::replaced`]), so a decider's drop frees
    /// nothing; a publication frees each once no reader holds it.
    worlds: Vec<Arc<StoreSnapshot>>,
    publications: u64,
    vetoes: Arc<Vetoes>,
    runs: Arc<[GatewayRun]>,
    spec: Arc<Applied>,
    /// The generation before the standing one, kept one apply longer: the publication letting
    /// go of its last world frees no stage; the next apply does ([`Self::apply`]).
    retired: Option<Arc<Applied>>,
    #[cfg(feature = "controller")]
    copy_indexes: Option<Arc<dyn CacheIndexes>>,
}

impl Writer {
    pub(super) fn new(origin: Instant) -> Self {
        Self {
            origin,
            #[cfg(feature = "controller")]
            members: Arc::default(),
            #[cfg(feature = "controller")]
            members_epoch: 0,
            worlds: Vec::new(),
            publications: 0,
            vetoes: Arc::default(),
            runs: Arc::default(),
            spec: Arc::new(Applied::unbound(origin)),
            retired: None,
            #[cfg(feature = "controller")]
            copy_indexes: None,
        }
    }

    pub(super) fn world(&self) -> Arc<StoreSnapshot> {
        #[cfg(feature = "controller")]
        let copies = self.spec.copies().map(|spec| {
            Arc::new(StoreSnapshot {
                origin: self.origin,
                members: Arc::clone(&self.members),
                members_epoch: self.members_epoch,
                vetoes: Arc::clone(&self.runs),
                spec: Arc::clone(spec),
                samples_decisions: false,
                copies: None,
            })
        });
        Arc::new(StoreSnapshot {
            origin: self.origin,
            #[cfg(feature = "controller")]
            members: Arc::clone(&self.members),
            #[cfg(feature = "controller")]
            members_epoch: self.members_epoch,
            vetoes: Arc::clone(&self.runs),
            spec: Arc::clone(&self.spec),
            #[cfg(feature = "controller")]
            samples_decisions: self.spec.engine().explain_sample() != 0,
            #[cfg(feature = "controller")]
            copies,
        })
    }

    /// The cell's swap pays each reader's borrow of the outgoing world into its count before it
    /// returns, so the count read here is every reader's.
    pub(super) fn replaced(&mut self, world: Arc<StoreSnapshot>) {
        self.publications += 1;
        if let Err(held) = Arc::try_unwrap(world) {
            self.worlds.push(held);
        }
    }

    /// The caller holds both store locks and has made its last check that may refuse; the returned
    /// old generation is to be dropped outside the store's lock, so no decider frees its stages.
    pub(super) fn apply(
        &mut self,
        spec: AppliedSpec,
    ) -> Result<(Arc<StoreSnapshot>, Option<Arc<Applied>>), StaleGeneration> {
        #[cfg(feature = "controller")]
        let next = Arc::new(self.spec.next(spec, self.copy_indexes.as_ref())?);
        #[cfg(not(feature = "controller"))]
        let next = Arc::new(self.spec.next(spec)?);
        let before = self.retired.replace(mem::replace(&mut self.spec, next));
        Ok((self.publish(), before))
    }

    #[cfg(feature = "controller")]
    pub(super) fn set_copy_indexes(&mut self, indexes: Arc<dyn CacheIndexes>) {
        if let Some(copies) = self.spec.copies() {
            copies.front().affinity().set_indexes(Arc::clone(&indexes));
        }
        self.copy_indexes = Some(indexes);
    }

    #[cfg(feature = "controller")]
    #[inline(never)]
    fn put(&mut self, id: WorkerId) -> bool {
        if self.members.contains(&id) {
            return false;
        }
        Arc::make_mut(&mut self.members).insert(id);
        self.members_epoch += 1;
        true
    }

    #[inline(never)]
    fn take(&mut self, id: WorkerId, at: Instant) -> bool {
        let mut moved = false;
        #[cfg(feature = "controller")]
        if self.members.contains(&id) {
            Arc::make_mut(&mut self.members).remove(&id);
            self.members_epoch += 1;
            moved = true;
        }
        if let Some(vetoes) = self.vetoes.without(id, at) {
            self.vetoes = Arc::new(vetoes);
            self.derive_vetoes();
            moved = true;
        }
        moved
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(super) fn join(&mut self, id: WorkerId) -> Option<Arc<StoreSnapshot>> {
        self.put(id).then(|| self.publish())
    }

    #[must_use]
    pub(super) fn leave(&mut self, id: WorkerId, at: Instant) -> Option<Arc<StoreSnapshot>> {
        self.take(id, at).then(|| self.publish())
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(super) fn replace(
        &mut self,
        old: WorkerId,
        new: WorkerId,
        at: Instant,
    ) -> Option<Arc<StoreSnapshot>> {
        let moved = [self.take(old, at), self.put(new)];
        moved.contains(&true).then(|| self.publish())
    }

    pub(super) fn lay(&mut self, ids: impl Iterator<Item = WorkerId>) -> Arc<StoreSnapshot> {
        let mut ids: Vec<WorkerId> = ids.collect();
        ids.sort_unstable();
        if let Some(vetoes) = self.vetoes.of_members(&ids) {
            self.vetoes = Arc::new(vetoes);
            self.derive_vetoes();
        }
        #[cfg(feature = "controller")]
        {
            let mut members = FxHashSet::with_capacity_and_hasher(ids.len(), Default::default());
            members.extend(ids);
            self.members = Arc::new(members);
            self.members_epoch += 1;
        }
        self.publish()
    }

    fn derive_vetoes(&mut self) {
        let mut runs: Vec<GatewayRun> = self
            .vetoes
            .by_gateway
            .iter()
            .map(|(&gateway, vetoes)| GatewayRun {
                gateway,
                vetoes: Arc::clone(vetoes),
            })
            .collect();
        runs.sort_unstable_by_key(|run| run.gateway);
        self.runs = runs.into();
    }

    #[must_use]
    pub(super) fn veto(
        &mut self,
        gateway: GatewayId,
        id: WorkerId,
        until: Option<Instant>,
        hold: Option<Instant>,
    ) -> Option<Arc<StoreSnapshot>> {
        let ends = until.map(|until| VetoEnds::new(until, hold));
        let vetoes = self.vetoes.with(gateway, id, ends)?;
        self.vetoes = Arc::new(vetoes);
        self.derive_vetoes();
        Some(self.publish())
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(super) fn replace_vetoes(
        &mut self,
        gw: GatewayId,
        vetoes: &[(WorkerId, Instant, Option<Instant>)],
    ) -> Option<Arc<StoreSnapshot>> {
        let mut list = Vec::from_iter(vetoes.iter().map(|&(id, u, h)| (id, VetoEnds::new(u, h))));
        list.sort_unstable_by_key(|&(id, _)| id);
        if self.vetoes.by_gateway.get(&gw).map_or(&[][..], |v| v) == list {
            return None;
        }
        let mut by_gateway = self.vetoes.by_gateway.clone();
        by_gateway.remove(&gw);
        if !list.is_empty() {
            by_gateway.insert(gw, list.into());
        }
        self.vetoes = Arc::new(Vetoes { by_gateway });
        self.derive_vetoes();
        Some(self.publish())
    }

    #[must_use]
    pub(super) fn drop_gateways(&mut self, gone: &[GatewayId]) -> Option<Arc<StoreSnapshot>> {
        let held = |gateway: &GatewayId| self.vetoes.by_gateway.contains_key(gateway);
        if !gone.iter().any(held) {
            return None;
        }
        let mut by_gateway = self.vetoes.by_gateway.clone();
        for gateway in gone {
            by_gateway.remove(gateway);
        }
        self.vetoes = Arc::new(Vetoes { by_gateway });
        self.derive_vetoes();
        Some(self.publish())
    }

    fn publish(&mut self) -> Arc<StoreSnapshot> {
        self.worlds
            .retain_mut(|world| Arc::get_mut(world).is_none());
        self.world()
    }

    /// How many worlds the writer published: the first world, made with the store, is not one.
    pub(super) fn publications(&self) -> u64 {
        self.publications
    }
}

fn seek<T>(sorted: &[T], from: usize, id: WorkerId, id_of: impl Fn(&T) -> WorkerId) -> usize {
    const ON_FOOT: usize = 8;
    let rest = sorted.get(from..).unwrap_or_default();
    let (near, far) = rest.split_at(rest.len().min(ON_FOOT));
    match near.iter().position(|entry| id_of(entry) >= id) {
        Some(step) => from + step,
        None => from + near.len() + far.partition_point(|entry| id_of(entry) < id),
    }
}
