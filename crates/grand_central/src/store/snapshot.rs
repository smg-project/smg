//! The store's published world (design 4.1 and 5.5): what the store
//! publishes together of one membership.
//!
//! One invariant: **a decision reads one publication.** A world is
//! everything the store published together: the gateways' standing
//! vetoes, a controller's list of every member's id, and the generation
//! they were published under ([`StoreSnapshot::spec`]). One load hands a
//! decision all of it, so the vetoes it reads and the engine with its
//! number are of one publication, never the vetoes of one and the engine of
//! the next. A published world never changes: a reader reads memory nobody
//! is writing, through no lock.
//!
//! **A world holds no row of a worker.** A decision reads a worker's facts
//! and its status on its worker object. A world names a worker by its id
//! alone: in a veto, and in the list of members a controller's decision
//! tests its pick against.
//!
//! **A membership write is in force when it answers.** A join's write puts
//! its worker's id among a controller's list of the members' ids and
//! publishes at once. A leave's takes the id out with every gateway's veto
//! on the worker, and publishes at once: the worker that left holds no
//! veto from there on. A refresh and a patch write their row and publish
//! nothing, and so does a status change: no world holds a row or a status.
//! The list is copied at each join and each leave, eight bytes a member,
//! and every world until the next shares it.
//!
//! **The store derives no pair class.** A model's pair classes are derived
//! by whoever holds its worker objects, from what its prefills and decodes
//! report ([`PairClasses::derive`](crate::store::pairing::PairClasses::derive)).
//!
//! **A veto is published in its gateway's run.** The writer keeps each
//! gateway's list by worker id and publishes the lists themselves, one run
//! a gateway, whatever models a vetoed worker serves: a decision reads
//! its gateway's run against the ids of its own list, and a veto on a
//! worker that list does not hold is passed over unread
//! ([`GatewayVetoes::standing_among`]). A veto's publication replaces its own gateway's
//! list and shares every other with the publication before. A veto leaves
//! with its worker in the leave's own write, so no publication shows a
//! veto on a worker that left, and that write drops the vetoes past their
//! end.

use std::{mem, sync::Arc, time::Instant};

use rustc_hash::FxHashMap;

#[cfg(feature = "in-process")]
use crate::engine::in_process::Loaded;
use crate::{
    document::spec::AppliedSpec,
    engine::view::WorkerId,
    store::{applied::Applied, workers::WorkerFacts, GatewayId, StaleGeneration},
};

#[cfg(test)]
#[path = "../../tests/unit/store/snapshot/tests/mod.rs"]
mod tests;

/// Microseconds from `origin` to `at`, saturating at both ends.
pub(super) fn micros(origin: Instant, at: Instant) -> u64 {
    u64::try_from(at.saturating_duration_since(origin).as_micros()).unwrap_or(u64::MAX)
}

/// A veto's two ends as the writer keeps them, with no kind. The veto masks
/// its worker until `until`. Its hold stands until `hold`, never past the
/// veto's own end: while it does, a decision of the gateway reads the worker
/// as behind an open breaker, a veto no rule lifts, and from then to the
/// veto's end as doubted
/// ([`MemoryStore::gateway_veto_noted`](crate::store::MemoryStore::gateway_veto_noted)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VetoEnds {
    until: Instant,
    hold: Option<Instant>,
}

impl VetoEnds {
    /// The ends as a door hands them: a hold past the veto's end is cut to
    /// it.
    fn new(until: Instant, hold: Option<Instant>) -> Self {
        Self {
            until,
            hold: hold.map(|hold| hold.min(until)),
        }
    }

    /// Whether the hold stands at `now`: the veto then stands too.
    fn held_at(self, now: Instant) -> bool {
        self.hold.is_some_and(|hold| hold > now)
    }

    /// The veto as a decision reads it at `now`, on the worker at `place`
    /// of its list: `None` past the veto's end.
    #[inline]
    fn standing(self, place: u32, now: Instant) -> Option<StandingVeto> {
        (self.until > now).then(|| StandingVeto {
            place,
            held: self.held_at(now),
        })
    }
}

/// A veto weighs forty bytes at the most, in a run and in a join a deciding
/// thread keeps of one: the figure the bound of a thread's joins is stated
/// by.
const _: () =
    assert!(size_of::<(WorkerId, VetoEnds)>() <= 40 && size_of::<(u32, VetoEnds)>() <= 40);

/// One gateway's standing vetoes, sorted by worker id: never empty. The
/// list is the writer's own ([`Vetoes`]), shared by every world until that
/// gateway's next write. A world holds a run for each gateway that holds a
/// veto, sorted by gateway: a reader finds the asking gateway's run among
/// them ([`run_of`]) and reads no other gateway's veto.
#[derive(Clone, Debug)]
struct GatewayRun {
    gateway: GatewayId,
    vetoes: Arc<[(WorkerId, VetoEnds)]>,
}

/// One gateway's standing vetoes, lent from a publication for one decision
/// ([`StoreSnapshot::gateway_vetoes`]): the publication's own run, read by
/// worker id.
///
/// A decision over worker lists names a worker by its id, and its list
/// states each id's place. It reads a veto by that id, so this reader
/// stands on the writer's own lists, which are by worker id ([`Vetoes`]).
#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GatewayVetoes<'a> {
    /// The publication's run of the gateway: `None` where it holds no
    /// veto.
    run: Option<&'a Arc<[(WorkerId, VetoEnds)]>>,
}

/// One standing veto as a decision over worker lists reads it: the place
/// of the vetoed worker in the decision's list, and whether the veto's
/// hold stands. While the hold stands no rule lifts the veto, as none
/// lifts an open breaker. From the hold's end to the veto's own the worker
/// is doubted alone.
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

/// How many ids a list holds for each veto of a run where a search of the
/// list for each veto costs less than one walk of its ids. A walk pays a
/// compare for each id, and a search pays the list's logarithm in steps
/// for each veto: counted, the two meet near 16 ids a veto over lists of
/// 64 to 256 ids.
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
    /// The run's vetoes, by worker id: none where the gateway holds none.
    fn vetoes(self) -> &'a [(WorkerId, VetoEnds)] {
        self.run.map_or(&[], |run| &run[..])
    }

    /// The vetoes that stand at `now` on the workers of one list, each by
    /// its worker's place in it, in rising order of worker id. `listed` is
    /// that list's ids in rising order, each beside its place. A veto on a
    /// worker the list does not hold is passed over unread, and a veto
    /// past its end is not handed, though its publication still holds it.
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

/// One gateway's run as a deciding thread holds it beside its joins of it
/// ([`GatewayVetoes::pinned`]). A published run is never written in
/// place: each write of a gateway's vetoes publishes a new list
/// ([`Vetoes::with`]), one that moves a veto's end alone too. So one
/// allocation is one run for as long as it is held, and the hold keeps
/// its address from a later run: "the same vetoes" is read off the
/// address ([`GatewayVetoes::address`]).
#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) struct PinnedRun(Arc<[(WorkerId, VetoEnds)]>);

#[cfg(feature = "controller")]
impl PinnedRun {
    /// How many vetoes the run holds: what the hold keeps in memory once
    /// the store let the run go.
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}

/// One run's vetoes on the workers of one list
/// ([`GatewayVetoes::kept_among`]), in rising order of place: each veto's
/// place and its two ends, never whether it stands.
/// [`Self::standing`] reads them at an instant.
#[cfg(feature = "controller")]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Kept(Box<[(u32, VetoEnds)]>);

#[cfg(feature = "controller")]
impl Kept {
    /// How many vetoes the join keeps.
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// The vetoes that stand at `now`, each as
    /// [`GatewayVetoes::standing_among`] hands it, in rising order of
    /// place.
    pub(crate) fn standing(&self, now: Instant) -> impl Iterator<Item = StandingVeto> + '_ {
        let kept = self.0.iter();
        kept.filter_map(move |&(place, ends)| ends.standing(place, now))
    }
}

/// What a deciding thread asks of a run to remember its join to a list.
#[cfg(feature = "controller")]
impl GatewayVetoes<'_> {
    /// Whether the gateway holds no veto in this publication: one test.
    pub(crate) fn is_none(self) -> bool {
        self.run.is_none()
    }

    /// How many vetoes the gateway's run holds.
    pub(crate) fn len(self) -> usize {
        self.vetoes().len()
    }

    /// The address of this publication's run of the gateway, and 0 where
    /// it holds no veto. It names the run for as long as something holds
    /// it ([`PinnedRun`]). It reads one word and moves no count.
    pub(crate) fn address(self) -> usize {
        self.run.map_or(0, |run| Arc::as_ptr(run).addr())
    }

    /// This publication's run held once more, for a thread's joins of it:
    /// `None` where the gateway holds no veto.
    pub(crate) fn pinned(self) -> Option<PinnedRun> {
        self.run.map(|run| PinnedRun(Arc::clone(run)))
    }

    /// The run joined to one list with no clock: every veto of the run on
    /// a worker of the list, its worker's place beside its two ends, in
    /// rising order of place. `listed` is as [`Self::standing_among`]
    /// takes it. What it keeps, read at an instant ([`Kept::standing`]),
    /// is what `standing_among` hands at that instant, for as long as the
    /// run and the list's ids are the ones joined. It is made by the join
    /// a decision made at each ask ([`StandingAmong::joined`]), and costs
    /// what that one costs.
    pub(crate) fn kept_among(self, listed: &[(WorkerId, u32)]) -> Kept {
        let mut kept = Vec::new();
        let handed = |ends: &VetoEnds, place| Some((place, *ends));
        let each = |(), veto| kept.push(veto);
        StandingAmong::joined(self.vetoes(), listed, handed, (), each);
        kept.sort_unstable_by_key(|&(place, _)| place);
        Kept(kept.into())
    }
}

/// One gateway's run read against one list's ids at one instant
/// ([`GatewayVetoes::standing_among`]). The run and the ids both rise by
/// worker id. A veto's two ends are read for a worker of the list alone.
///
/// `next` hands one veto a call, its worker found by a search of the list.
/// `for_each` reads the run whole in one pass ([`Self::joined`]): a
/// decision reads so.
#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(
        dead_code,
        reason = "a controller's decision over worker lists reads its gateway's vetoes here"
    )
)]
#[derive(Debug)]
pub(crate) struct StandingAmong<'a> {
    /// The vetoes not yet read.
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
    /// The place in `listed` of the worker `veto` is on: by a search of
    /// the list.
    fn place_of(listed: &[(WorkerId, u32)], veto: &(WorkerId, VetoEnds)) -> Option<u32> {
        let at = listed.binary_search_by_key(&veto.0, |&(id, _)| id).ok()?;
        Some(listed.get(at)?.1)
    }

    /// `veto` where it stands on a worker of the list: the worker by a
    /// search of the list.
    fn sought(&self, veto: &(WorkerId, VetoEnds)) -> Option<StandingVeto> {
        let place = Self::place_of(self.listed, veto)?;
        veto.1.standing(place, self.now)
    }

    /// The run `vetoes` whole, joined to the ids `listed`. `handed` is
    /// asked of each veto on a worker of the list, with the veto's two
    /// ends and the worker's place, and `each` takes what it answers.
    /// Where the list holds [`SEARCHED`] ids a veto or more, each veto's
    /// worker is sought ([`Self::place_of`]): a few vetoes over a long
    /// list. Else one walk of the ids beside the vetoes joins the two: a
    /// veto under the next listed id costs one compare, and past the
    /// list's last id no veto behind is on a worker of the list.
    ///
    /// Kept out of line, so that a read of no veto pays one test and no
    /// call ([`Iterator::fold`]).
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

    /// What `for_each` runs. A gateway that holds no veto, the common
    /// one, pays this test alone.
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

/// The most runs a world holds where a reader still walks to its own, past
/// half of them at the most; above it the run is found by search. A few
/// gateways that each hold a veto is the shape a fleet has, and
/// there a walk reads the runs in order while a search waits for each of
/// its steps. The count is where the walk's farthest place, the middle,
/// met the search when the two were timed alone.
const WALKED_RUNS: usize = 160;

/// The runs a walk passes in one step while every one of them is short of
/// the gateway it seeks. A walk run by run is a loop of a few instructions
/// whose time follows where the build's text puts it; by strides the walk
/// is the shorter wherever it sits.
const STRIDE: usize = 4;

/// `gateway`'s run among a world's runs, sorted by gateway. While the runs
/// are at most [`WALKED_RUNS`] the two ends are asked first, which is the
/// whole answer where one gateway alone holds a veto, and a gateway
/// between them is walked to from the nearer end, over the runs between
/// the two ends alone: from the front to the first gateway not under it,
/// or from the back to the first not above it, [`STRIDE`] runs a step
/// while a whole stride is short of it. Above that count the run is found
/// by one search.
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
    // The middle run says which half holds the gateway's. From either end
    // the walk passes a stride while the stride's far run is short of the
    // gateway, then goes run by run.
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

/// The gateways' vetoes as the writer keeps them: per gateway its vetoed
/// workers by id, each with its ends. Replaced whole at each of the four
/// writes that change them, all rare: a veto's write, a gateway's leaving
/// that takes its whole list, a leave's write, which takes the departed
/// worker's vetoes with its row and drops a veto past its end, and a cut
/// laid whole, which keeps the vetoes on its members alone. A world
/// carries the lists themselves, a run a gateway ([`GatewayRun`]).
#[derive(Debug, Default)]
struct Vetoes {
    by_gateway: FxHashMap<GatewayId, Arc<[(WorkerId, VetoEnds)]>>,
}

impl Vetoes {
    /// The vetoes with `gateway`'s veto on `id` set to `ends`, or cleared;
    /// `None` when that changes nothing.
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

    /// The vetoes less every gateway's veto on `id`, a worker that left at
    /// `at`, and less each veto that ended at or before `at`: a worker's
    /// vetoes leave with its row, and what the clock has ended leaves by
    /// the store's own clock. `None` when that takes none out.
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

    /// The vetoes on the workers in `members`, a list sorted by id, when
    /// some veto names a worker outside it: for a cut laid whole, whose
    /// rows replace every row that stood.
    fn of_members(&self, members: &[WorkerId]) -> Option<Self> {
        /// The entries of `list` on a worker in `members`. Both rise by
        /// worker id: one walk over each joins them.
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

/// Everything the store publishes together, as one publication left it. A
/// decision borrows it
/// ([`MemoryStore::deciding`](crate::store::MemoryStore::deciding)) for the
/// engine of its generation and its gateway's standing vetoes. A world never
/// changes once published.
pub struct StoreSnapshot {
    origin: Instant,
    /// Every member's id, in id order, as the last join or leave ahead of
    /// this publication left the list ([`Self::lists`]).
    #[cfg(feature = "controller")]
    members: Arc<[WorkerId]>,
    /// The standing vetoes, a run a gateway, sorted by gateway: empty
    /// while no veto stands in the store.
    vetoes: Arc<[GatewayRun]>,
    /// The generation this publication was made under: its document as the
    /// store's engine holds it, and its number, read with the vetoes in one
    /// load.
    spec: Arc<Applied>,
    /// The served decider reads this with the world, before following
    /// the pointer to the generation.
    #[cfg(feature = "controller")]
    samples_decisions: bool,
}

impl std::fmt::Debug for StoreSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreSnapshot").finish_non_exhaustive()
    }
}

impl StoreSnapshot {
    /// The generation this world was published under: the engine a decision
    /// beside these vetoes runs, and its number. The store starts under the
    /// unbound generation ([`AppliedSpec::unbound`]), and a reader that saw
    /// a generation never sees a lower one: the store's one entry
    /// ([`MemoryStore::apply`](crate::store::MemoryStore::apply)) admits a
    /// number above the standing one alone.
    ///
    /// The store's deciding door
    /// ([`MemoryStore::deciding`](crate::store::MemoryStore::deciding))
    /// hands the engine under a borrow of the world, never an owned world,
    /// whose shared count a deciding thread would write.
    pub fn spec(&self) -> &AppliedSpec {
        &self.spec
    }

    /// This publication's document as its store holds it ([`Applied`]):
    /// what a word of the store's membership and its host's tick reach.
    pub(crate) fn applied(&self) -> &Applied {
        &self.spec
    }

    /// The store's engine with this publication's document, as one
    /// decision reads it ([`Applied::front`]): a decision over this world
    /// runs under the document the world was published under, whatever
    /// document the store applied since. Handed under the borrow of the
    /// world, as the document is.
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

    /// `at` in the store's clock: microseconds since the store's origin.
    pub fn micros(&self, at: Instant) -> u64 {
        micros(self.origin, at)
    }

    /// Whether worker `id` was a member when this world was published:
    /// one that serves a model, or one that offers none. Its join's write
    /// listed it, and no leave took it out since. One binary search of the
    /// members by id. It is the test of a decision's pick: a worker this
    /// world does not list is asked of the store
    /// ([`MemoryStore::lists`](crate::store::MemoryStore::lists)).
    #[cfg(feature = "controller")]
    pub(crate) fn lists(&self, id: WorkerId) -> bool {
        self.members.binary_search(&id).is_ok()
    }

    /// `gateway`'s standing vetoes, lent for one decision and read by
    /// worker id against the decision's own list
    /// ([`GatewayVetoes::standing_among`]). Nothing is copied. Where no
    /// veto stands in the store no run is read.
    ///
    /// The run holds every veto of the gateway, whatever its worker
    /// serves. The read passes over a worker the decision's list does not
    /// hold: one of another model or role, one another gateway alone
    /// reaches, and a list can be of another membership. A deciding
    /// thread makes that read once for a run and a list and keeps what it
    /// found: its later decisions pass over nothing.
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

/// The models `old` serves in its role and `new` does not, where both are
/// one worker's facts under one registration: every model of the old list
/// where the role moved, and the old list less the new where it did not.
/// None where the worker left no model: a refresh, an offer that moved
/// among the models it keeps, a model added. The names move out of the
/// facts the write replaced, which end here: a write that takes no model
/// off frees them whole ahead of its world and allocates nothing for the
/// list.
pub(super) fn left_models(old: WorkerFacts, new: &WorkerFacts) -> Vec<String> {
    let moved = old.role != new.role;
    let mut models = old.models;
    models
        .extract_if(.., |model| moved || !new.models.contains(model))
        .collect()
}

/// The write side of the world, behind one lock of the store: the
/// members' ids, the gateways' vetoes and the worlds a reader still holds.
/// Every write that publishes hands back the world it made; the store
/// shows it under the same lock, so the worlds reach the deciders in the
/// order they were made.
pub(super) struct Writer {
    origin: Instant,
    /// Every member's id, in id order. A join's write puts its id in, a
    /// leave's takes it out and a cut laid whole replaces the list: each
    /// copies it once, eight bytes a member, and a world carries the list
    /// itself ([`StoreSnapshot::lists`]).
    #[cfg(feature = "controller")]
    members: Arc<[WorkerId]>,
    /// Every replaced world a reader still held when the cell let it go
    /// ([`Self::replaced`]), until a publication finds no reader holding it
    /// and lets it go. The cell holds the standing world and the writer
    /// each of these, so a decision that drops the last reader's hold
    /// frees nothing: not the world, its vetoes, its members' ids nor its
    /// generation.
    worlds: Vec<Arc<StoreSnapshot>>,
    /// How many worlds the writer published.
    publications: u64,
    vetoes: Arc<Vetoes>,
    /// The vetoes as the world carries them: a run a gateway, sorted by
    /// gateway, built again at each write that changes a list.
    runs: Arc<[GatewayRun]>,
    /// The generation every world is published under until the next is
    /// applied: the unbound one at the start.
    spec: Arc<Applied>,
    /// The generation before the standing one, kept one apply longer: the
    /// publication that lets go of the last world published under it
    /// frees no stage, the next apply does. The stages its successor did
    /// not keep stay resident that long, with what they held when it was
    /// replaced. The session table and the records of sent prefixes are
    /// the engine's, one for the store's life.
    retired: Option<Arc<Applied>>,
}

impl Writer {
    /// The write side of a store with no member, whose clock starts at
    /// `origin`.
    pub(super) fn new(origin: Instant) -> Self {
        Self {
            origin,
            #[cfg(feature = "controller")]
            members: Arc::default(),
            worlds: Vec::new(),
            publications: 0,
            vetoes: Arc::default(),
            runs: Arc::default(),
            spec: Arc::new(Applied::unbound(origin)),
            retired: None,
        }
    }

    /// A world of everything published so far: one small object. Nothing
    /// is built here.
    pub(super) fn world(&self) -> Arc<StoreSnapshot> {
        Arc::new(StoreSnapshot {
            origin: self.origin,
            #[cfg(feature = "controller")]
            members: Arc::clone(&self.members),
            vetoes: Arc::clone(&self.runs),
            spec: Arc::clone(&self.spec),
            #[cfg(feature = "controller")]
            samples_decisions: self.spec.engine().explain_sample() != 0,
        })
    }

    /// Take back the world the cell let go as its successor was shown. One
    /// no reader holds is freed here, by the write, as a world always was;
    /// one a reader holds is kept among `worlds`, so that reader's hold is
    /// not the last. The cell's swap pays each reader's borrow of the
    /// outgoing world into its count before it returns, so the count read
    /// here is every reader's.
    pub(super) fn replaced(&mut self, world: Arc<StoreSnapshot>) {
        if let Err(held) = Arc::try_unwrap(world) {
            self.worlds.push(held);
        }
    }

    /// Publish every world from here on under `spec`, the first at once:
    /// the standing membership under the new generation. A number at or
    /// under the standing one is refused by naming the standing one, and
    /// nothing is published: the number only rises, so no reader sees a
    /// generation and then a lower one.
    ///
    /// The generation is put in place of the standing one on the store's
    /// engine first ([`Applied::next`]), which refuses the number: the
    /// caller holds both the store's locks and asked its last word.
    ///
    /// The generation this one replaces is kept until the next apply, and
    /// the one kept until now is handed back for the caller to let go
    /// outside the store's lock: the stages a generation's successor did
    /// not keep are freed by the thread that applies, never by a decider.
    /// A world a decider holds across two applies keeps its generation
    /// past the hand-back: those stages then go with that world, at the
    /// publication that lets it go.
    pub(super) fn apply(
        &mut self,
        spec: AppliedSpec,
    ) -> Result<(Arc<StoreSnapshot>, Option<Arc<Applied>>), StaleGeneration> {
        let next = Arc::new(self.spec.next(spec)?);
        let before = self.retired.replace(mem::replace(&mut self.spec, next));
        Ok((self.publish(), before))
    }

    /// Put `id` among the members' ids, at its place. `false` where the
    /// list holds it already.
    #[cfg(feature = "controller")]
    fn put(&mut self, id: WorkerId) -> bool {
        let Err(at) = self.members.binary_search(&id) else {
            return false;
        };
        let (under, over) = self.members.split_at(at);
        let with = under.iter().chain([&id]).chain(over);
        self.members = with.copied().collect();
        true
    }

    /// Take `id` out of the members' ids, and with it every gateway's veto
    /// on the worker and each veto past its end at `at`: no publication
    /// shows a veto on a worker that left. `false` where that moved
    /// nothing.
    fn take(&mut self, id: WorkerId, at: Instant) -> bool {
        let mut moved = false;
        #[cfg(feature = "controller")]
        if let Ok(place) = self.members.binary_search(&id) {
            let (under, from) = self.members.split_at(place);
            let over = from.get(1..).unwrap_or_default();
            self.members = under.iter().chain(over).copied().collect();
            moved = true;
        }
        if let Some(vetoes) = self.vetoes.without(id, at) {
            self.vetoes = Arc::new(vetoes);
            self.derive_vetoes();
            moved = true;
        }
        moved
    }

    /// The member `id` joined: every world from the one this publishes
    /// lists it. One copy of the members' ids. `None` where the list held
    /// it. A build with no controller keeps no list, and a join publishes
    /// nothing there.
    #[cfg(feature = "controller")]
    #[must_use]
    pub(super) fn join(&mut self, id: WorkerId) -> Option<Arc<StoreSnapshot>> {
        self.put(id).then(|| self.publish())
    }

    /// The member `id` left at `at`: no world from the one this publishes
    /// lists it or holds a veto on it. `None` where nothing moved.
    #[must_use]
    pub(super) fn leave(&mut self, id: WorkerId, at: Instant) -> Option<Arc<StoreSnapshot>> {
        self.take(id, at).then(|| self.publish())
    }

    /// A key's next life: the member `old` left at `at` and `new` joined,
    /// in one publication.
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

    /// A cut laid whole: the members are `ids` from the world this
    /// publishes, and a veto on a worker outside them leaves.
    pub(super) fn lay(&mut self, ids: impl Iterator<Item = WorkerId>) -> Arc<StoreSnapshot> {
        let mut ids: Vec<WorkerId> = ids.collect();
        ids.sort_unstable();
        if let Some(vetoes) = self.vetoes.of_members(&ids) {
            self.vetoes = Arc::new(vetoes);
            self.derive_vetoes();
        }
        #[cfg(feature = "controller")]
        {
            self.members = ids.into();
        }
        self.publish()
    }

    /// The world's runs built again from the gateways' lists: one run a
    /// gateway, sorted by gateway, each the gateway's own list. No run at
    /// all while no veto stands.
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

    /// Set `gateway`'s veto on `id` until `until` and its hold until `hold`,
    /// never past the veto's own end, or clear both, and publish at once;
    /// `None` when the write changes neither end.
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

    /// Lift every veto of the gateways in `gone` and publish once: they
    /// are gone past their grace period. `None` when none of them held a
    /// veto.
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

    /// The one door every publication goes through: one world of what the
    /// writer holds. A publication never waits for a reader.
    ///
    /// A controller's world names in its runs of vetoes that world's
    /// members alone. A veto is written for a worker with a row, under the
    /// store's membership lock, by the store's two veto doors and no other
    /// writer. A join lists its member in the world its write publishes. A
    /// leave takes the member's vetoes out with its id. A cut laid whole
    /// keeps its members' vetoes alone.
    fn publish(&mut self) -> Arc<StoreSnapshot> {
        // A world no reader holds any more is let go here, by a write.
        self.worlds
            .retain_mut(|world| Arc::get_mut(world).is_none());
        self.publications += 1;
        self.world()
    }

    /// How many worlds the writer published: the first world, made with
    /// the store, is not one.
    pub(super) fn publications(&self) -> u64 {
        self.publications
    }
}

/// The first index at or after `from` whose worker id is not under `id`,
/// in a list sorted by worker id: a few steps on foot, then a search of
/// what is left. A walk over ids in rising order pays for the distance it
/// moves: two sorted lists are joined in one pass, and a short list still
/// skips a long one by search.
fn seek<T>(sorted: &[T], from: usize, id: WorkerId, id_of: impl Fn(&T) -> WorkerId) -> usize {
    const ON_FOOT: usize = 8;
    let rest = sorted.get(from..).unwrap_or_default();
    let (near, far) = rest.split_at(rest.len().min(ON_FOOT));
    match near.iter().position(|entry| id_of(entry) >= id) {
        Some(step) => from + step,
        None => from + near.len() + far.partition_point(|entry| id_of(entry) < id),
    }
}
