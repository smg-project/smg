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
//! **A membership write owes its build.** A registration, its refresh and
//! a patch write their row and leave one membership build owed. The store's
//! host pays it at the window's end for every write since the last, so a
//! storm of joins builds once a window, and an asker pays it at
//! once ([`MemoryStore::publish_now`](crate::store::MemoryStore::publish_now)).
//! A removal and a replaced incarnation pay the build before they answer:
//! the worker that left is listed no more and holds no veto from there on,
//! and a storm of removals builds once a removal. So does a registration
//! that takes its worker off a model.
//!
//! What a membership build derives (a controller's list of the members'
//! ids) is built once and shared by every world until the next membership
//! build. Between two membership builds a publication derives nothing: it
//! is one small object.
//!
//! **The store derives no pair class.** A model's pair classes are derived
//! by whoever holds its worker objects, from what its prefills and decodes
//! report ([`PairClasses::derive`](crate::store::pairing::PairClasses::derive)).
//!
//! **The store publishes at its own rate, never at its writers'.** Every
//! deciding thread fetches every publication, so the build the membership
//! writes left owed is published once per [`PUBLISH_WINDOW`], and a veto
//! or a leave at once, through the same door. A status change publishes
//! no world: none holds a status. The store names the instant the build is
//! due ([`MemoryStore::publish_due`](crate::store::MemoryStore::publish_due)).
//!
//! **A veto is published in its gateway's run.** The writer keeps each
//! gateway's list by worker id and publishes the lists themselves, one run
//! a gateway, whatever models a vetoed worker serves: a decision reads
//! its gateway's run against the ids of its own list, and a veto on a
//! worker that list does not hold is passed over unread
//! ([`GatewayVetoes::standing_among`]). A veto's publication replaces its own gateway's
//! list and shares every other with the publication before. A membership
//! build paid at a window's end drops the vetoes past their end first. A
//! veto leaves with its worker in the membership build's own step, so no
//! publication shows a veto on a worker that left.

#![expect(
    clippy::exhaustive_structs,
    reason = "the store's views for a decision leave the crate, and their types with them"
)]

use std::{
    mem,
    sync::Arc,
    time::{Duration, Instant},
};

use rustc_hash::FxHashMap;

#[cfg(feature = "in-process")]
use crate::engine::in_process::Loaded;
use crate::{
    document::spec::{AppliedSpec, ViewLists},
    engine::view::WorkerId,
    store::{
        applied::Applied,
        workers::{WorkerFacts, WorkerRow},
        GatewayId, StaleGeneration,
    },
};

#[cfg(test)]
#[path = "../../tests/unit/store/snapshot/tests/mod.rs"]
mod tests;

/// How long a build the membership writes left owed may wait for its
/// publication: the window the gateway's load monitor publishes pushed
/// records by. A test hands its own to
/// [`MemoryStore::with_publish_window`](crate::store::MemoryStore::with_publish_window).
pub const PUBLISH_WINDOW: Duration = Duration::from_millis(20);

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
/// workers by id, each with its ends. Replaced whole at each of the
/// four writes that change them, all rare: a veto's write, a gateway's
/// leaving that takes its whole list, a membership write that takes a
/// departed worker's vetoes with its row, and a build paid at a window's
/// end, which drops a veto past its end. A world carries the lists
/// themselves, a run a gateway ([`GatewayRun`]).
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

    /// The vetoes still standing at `at`, when some veto ended at or before
    /// it: what the clock has ended leaves by the store's own clock.
    fn standing_at(&self, at: Instant) -> Option<Self> {
        let stands = |&(_, ends): &(WorkerId, VetoEnds)| ends.until > at;
        if self.by_gateway.values().all(|list| list.iter().all(stands)) {
            return None;
        }
        let mut by_gateway = FxHashMap::default();
        for (gateway, list) in &self.by_gateway {
            let kept: Vec<(WorkerId, VetoEnds)> = list.iter().copied().filter(stands).collect();
            if !kept.is_empty() {
                by_gateway.insert(*gateway, kept.into());
            }
        }
        Some(Self { by_gateway })
    }

    /// The vetoes on the workers in `members`, a list sorted by id, when
    /// some veto names a worker outside it: a worker's vetoes leave with
    /// its row.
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

/// How many members of the standing membership name an engine family or a
/// zone that the standing generation's list, which holds entries, does not
/// hold. A family is a member's runtime name by the reading the store was
/// built with, and what the count says of a counted member's candidate is
/// said where a host reads it
/// ([`MemoryStore::outside_lists`](crate::store::MemoryStore::outside_lists)).
/// Counted wherever the members are read under the lists: at a membership
/// build and at an apply that changes them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutsideLists {
    /// Members outside `view.engines`.
    pub engines: u32,
    /// Members outside `view.zones`.
    pub zones: u32,
}

/// Everything the store publishes together, as one publication left it. A
/// decision borrows it
/// ([`MemoryStore::deciding`](crate::store::MemoryStore::deciding)) for the
/// engine of its generation and its gateway's standing vetoes. A world never
/// changes once published.
pub struct StoreSnapshot {
    origin: Instant,
    /// Every member the last membership build read, by id and in id
    /// order: one that serves a model, and one that offers none
    /// ([`Self::lists`]). Built once a membership build and shared by
    /// every world published until the next.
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

    /// Whether worker `id` was a member when this world's membership was
    /// built: one that serves a model, or one that offers none. One binary
    /// search of the members by id. It is the test of a decision's pick: a
    /// worker this world does not list is asked of the store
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

/// Whether one member names an engine family or a zone outside the standing
/// generation's lists, as last read ([`Writer::relist`], [`Writer::list`]).
#[derive(Clone, Copy)]
struct Held {
    id: WorkerId,
    /// The revision of the member's row at the read: a write of the row's
    /// facts moves it.
    revision: u64,
    engine_outside: bool,
    zone_outside: bool,
}

impl Held {
    /// What `member` reads under `lists`: the two bits alone, so its labels
    /// are not read ([`ViewLists::outside`]). The list of engine families
    /// is asked for the member's runtime name as `runtime_name` reads it:
    /// the writer hands the reading its store was built with
    /// ([`Writer::runtime_name`]). Lists that name no family leave no
    /// member outside them by its family, so no name is read under them:
    /// lists of zones alone pay for no reading. Under lists that name one,
    /// every member's name is handed to the reading, an empty one too:
    /// what a name states is the reading's to say.
    fn read(lists: &ViewLists, member: &WorkerRow, runtime_name: fn(&str) -> &str) -> Self {
        let facts = &member.facts;
        let family = if lists.names_a_family() {
            runtime_name(&facts.engine_kind)
        } else {
            ""
        };
        let (engine_outside, zone_outside) = lists.outside(family, facts.zone.as_deref());
        Self {
            id: member.id,
            revision: member.revision,
            engine_outside,
            zone_outside,
        }
    }
}

/// A member's runtime name as its row states it: how a store reads the name
/// where its host handed it no reading of its own.
pub(super) fn as_stated(runtime: &str) -> &str {
    runtime
}

/// The models `old` stands in a pool of and `new` does not, where both are
/// one worker's facts under one registration: every model of the old list
/// where the role moved, and the old list less the new where it did not.
/// None where the worker left no pool: a refresh, an offer that moved
/// inside its pools, a model added. The names move out of the facts the
/// write replaced, which end here: a write that takes no model off frees
/// them whole ahead of its world and allocates nothing for the list.
pub(super) fn left_models(old: WorkerFacts, new: &WorkerFacts) -> Vec<String> {
    let moved = old.role != new.role;
    let mut models = old.models;
    models
        .extract_if(.., |model| moved || !new.models.contains(model))
        .collect()
}

/// The write side of the world, behind one lock of the store: the
/// gateways' vetoes, the worlds a reader still holds, and the publication
/// window. Every write that publishes hands
/// back the world it made; the store shows it under the same lock, so the
/// worlds reach the deciders in the order they were made.
pub(super) struct Writer {
    window: Duration,
    origin: Instant,
    /// The members' ids as the last membership build listed them: every
    /// world carries them until the next ([`StoreSnapshot::lists`]).
    #[cfg(feature = "controller")]
    members: Arc<[WorkerId]>,
    /// How many membership builds were made.
    builds: u64,
    /// Every replaced world a reader still held when the cell let it go
    /// ([`Self::replaced`]), until a publication finds no reader holding it
    /// and lets it go. The cell holds the standing world and the writer
    /// each of these, so a decision that drops the last reader's hold
    /// frees nothing: not the world, its vetoes, its list of members nor
    /// its generation.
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
    /// The standing members outside the standing generation's lists.
    outside: OutsideLists,
    /// How a member's runtime name is read before the list of engine
    /// families is asked for it, as the writer was made with it
    /// ([`Self::new`]): as the row states it ([`as_stated`]), unless the
    /// store was built with its host's own reading.
    runtime_name: fn(&str) -> &str,
    /// What each member reads under the standing generation's lists, in id
    /// order, beside the revision of its row it was read at. A
    /// membership build reads a member again only where that revision
    /// moved, so it reads the members written since the last build and
    /// carries every other's. Empty while the generation's lists name no
    /// engine family and no zone: no member stands outside such lists.
    listed: Vec<Held>,
    /// The build before's `listed`, kept for its room.
    listed_spare: Vec<Held>,
    /// The last publication the window counts from: a window's end.
    last_window: Option<Instant>,
    /// The build the membership writes since the last one left owed, by the
    /// instant the first of them was written: the build is due from then,
    /// or from the window's end where that is later. `None` while no
    /// write waits for its build.
    owed: Option<Instant>,
}

impl Writer {
    /// The write side of a store with no member, whose clock starts at
    /// `origin`. It reads a member's runtime name through `runtime_name`
    /// before it asks a list of engine families for the name
    /// ([`Held::read`]), for the writer's life.
    pub(super) fn new(window: Duration, origin: Instant, runtime_name: fn(&str) -> &str) -> Self {
        Self {
            window,
            origin,
            #[cfg(feature = "controller")]
            members: Arc::default(),
            builds: 0,
            worlds: Vec::new(),
            publications: 0,
            vetoes: Arc::default(),
            runs: Arc::default(),
            spec: Arc::new(Applied::unbound(origin)),
            retired: None,
            outside: OutsideLists::default(),
            runtime_name,
            listed: Vec::new(),
            listed_spare: Vec::new(),
            last_window: None,
            owed: None,
        }
    }

    /// A world of everything published so far: one small object. Nothing
    /// derived is built here.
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
    /// generation and then a lower one. A generation whose lists differ
    /// from the standing one's has each of `members`, the standing
    /// membership, read again under them, so the members outside the lists
    /// are counted under the generation's own lists from its first world.
    ///
    /// No membership build is paid here, whatever the generation's pairing
    /// mode: the store derives no pair class, and a build the membership
    /// writes left owed stays owed.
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
    pub(super) fn apply<'a>(
        &mut self,
        spec: AppliedSpec,
        members: impl Iterator<Item = &'a WorkerRow>,
    ) -> Result<(Arc<StoreSnapshot>, Option<Arc<Applied>>), StaleGeneration> {
        let relisted = spec.lists() != self.spec.lists();
        let next = Arc::new(self.spec.next(spec)?);
        let before = self.retired.replace(mem::replace(&mut self.spec, next));
        if relisted {
            self.list(members);
        }
        Ok((self.publish(), before))
    }

    /// Read every member under the standing generation's lists and count
    /// those outside them. For an apply whose lists differ: a membership
    /// build reads the members written since the last and carries every
    /// other's ([`Writer::relist`]). Lists that name no engine family and
    /// no zone leave no member outside: no member is read under them.
    fn list<'a>(&mut self, members: impl Iterator<Item = &'a WorkerRow>) {
        let Self {
            spec,
            outside,
            runtime_name,
            listed: held,
            ..
        } = self;
        let lists = spec.lists();
        *outside = OutsideLists::default();
        held.clear();
        if !lists.names_a_family_or_zone() {
            return;
        }
        for member in members {
            let read = Held::read(lists, member, *runtime_name);
            outside.engines += u32::from(read.engine_outside);
            outside.zones += u32::from(read.zone_outside);
            held.push(read);
        }
        held.sort_unstable_by_key(|held| held.id);
    }

    /// The standing members outside the standing generation's lists.
    pub(super) fn outside(&self) -> OutsideLists {
        self.outside
    }

    /// Forget the fields read under the generation's lists. A snapshot
    /// can give the same id and revision different facts.
    pub(super) fn clear_listed(&mut self) {
        self.listed.clear();
    }

    /// What the members of a membership build read under the standing
    /// generation's lists, and the count of those outside them: carried
    /// from the last read where a member's row stands at the revision it
    /// was read at, read again where it moved or is new. A build so reads
    /// the members written since the last. `members` stand in id order.
    ///
    /// Lists that name no engine family and no zone leave no member outside
    /// them. Under such lists the pass ends at its first test: nothing was
    /// read under them, and the apply that brought them cleared what stood
    /// ([`Self::list`]).
    fn relist(&mut self, members: &[(WorkerId, &WorkerRow)]) {
        let lists = self.spec.lists();
        if !lists.names_a_family_or_zone() {
            return;
        }
        let outgoing = mem::take(&mut self.listed);
        let mut incoming = mem::take(&mut self.listed_spare);
        incoming.clear();
        let mut from = 0;
        let mut outside = OutsideLists::default();
        for &(_, member) in members {
            while outgoing.get(from).is_some_and(|held| held.id < member.id) {
                from += 1;
            }
            let read = match outgoing.get(from) {
                Some(held) if held.id == member.id && held.revision == member.revision => *held,
                _ => Held::read(lists, member, self.runtime_name),
            };
            outside.engines += u32::from(read.engine_outside);
            outside.zones += u32::from(read.zone_outside);
            incoming.push(read);
        }
        self.listed = incoming;
        self.listed_spare = outgoing;
        self.outside = outside;
    }

    /// Read the membership `members` and publish it through the one door:
    /// a controller's list of the members' ids, and the vetoes less those
    /// of a worker that left. Whether a member stands outside the standing
    /// generation's lists is read where its row's revision moved since it
    /// was last read, and carried where it stands ([`Self::relist`]).
    pub(super) fn rebuild<'a>(
        &mut self,
        members: impl Iterator<Item = &'a WorkerRow>,
    ) -> Arc<StoreSnapshot> {
        // A build takes in every membership write: none stays owed.
        self.owed = None;
        self.builds += 1;
        // The members in id order, by this write's one sort, each id beside
        // its row: an id is one member, so the ids are pushed in order.
        let mut members: Vec<(WorkerId, &'a WorkerRow)> =
            members.map(|member| (member.id, member)).collect();
        members.sort_unstable_by_key(|&(id, ..)| id);
        // What the members read under the standing generation's lists, in a
        // walk of its own: the walk below holds no line of it. A generation
        // with no list costs the build this one test. Nothing was read
        // under it, and the apply that took the lists away cleared what
        // stood ([`Self::list`]).
        if !self.spec.lists().is_empty() {
            self.relist(&members);
        }
        // Every member's id, in the id order of this write's one sort: one
        // that serves a model, and one that offers none.
        #[cfg(feature = "controller")]
        {
            self.members = members.iter().map(|&(id, _)| id).collect();
            debug_assert!(self.members.is_sorted_by(|a, b| a < b));
        }
        // A worker's vetoes leave with it, in this write's own hold: no
        // publication shows a veto on a worker that left. The vetoes read
        // the members' ids off a list of their own: a membership build with
        // no veto standing collects none for them.
        if !self.vetoes.by_gateway.is_empty() {
            let ids: Vec<WorkerId> = members.iter().map(|&(id, ..)| id).collect();
            if let Some(vetoes) = self.vetoes.of_members(&ids) {
                self.vetoes = Arc::new(vetoes);
            }
        }
        self.derive_vetoes();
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

    /// When the build the membership writes left owed is due: the end of
    /// the window the last publication opened. A build owed past that end,
    /// or with no window opened yet, is due from its first write. `None`
    /// when none is owed, and for a window the clock cannot add.
    pub(super) fn due(&self) -> Option<Instant> {
        let end = self.last_window.map(|last| self.window_end(last));
        match (self.owed, end) {
            (Some(since), None) => Some(since),
            (Some(since), Some(end)) => end.map(|end| end.max(since)),
            (None, _) => None,
        }
    }

    /// A membership write moved the rows of record: the membership is built
    /// again once, when the window ends ([`Writer::due`]), for every write
    /// since the last build. A write that pays its own build has them
    /// built at once, with every write the window held. `at` is when this
    /// write was written. `true` where no build was owed before: the write
    /// named an instant the host has not read.
    pub(super) fn owe(&mut self, at: Instant) -> bool {
        let first = self.owed.is_none();
        if first {
            self.owed = Some(at);
        }
        first
    }

    /// Whether a build is owed and due at `now`: the store pays it with the
    /// membership in hand ([`Writer::build_owed`]).
    pub(super) fn build_due(&self, now: Instant) -> bool {
        self.owed.is_some() && self.due().is_some_and(|due| now >= due)
    }

    /// Pay the build the membership writes left owed, over `members`, the
    /// standing membership. A host pays it at
    /// the window's end, `at`, which opens the next window and lets the
    /// vetoes past their end go. An asked build names no instant and leaves
    /// the window as it stands. `None` when no build is owed: another call
    /// paid it.
    #[must_use]
    pub(super) fn build_owed<'a>(
        &mut self,
        at: Option<Instant>,
        members: impl Iterator<Item = &'a WorkerRow>,
    ) -> Option<Arc<StoreSnapshot>> {
        self.owed.take()?;
        if let Some(at) = at {
            self.last_window = Some(at);
            // A veto that ended at or before the window's instant leaves the
            // table here and waits for no gateway's clear: the build derives
            // every run from the vetoes that stand.
            if let Some(vetoes) = self.vetoes.standing_at(at) {
                self.vetoes = Arc::new(vetoes);
            }
        }
        Some(self.rebuild(members))
    }

    /// The end of the window `last` opened; `None` for a window so long
    /// that the clock cannot add it, which no instant ends.
    fn window_end(&self, last: Instant) -> Option<Instant> {
        last.checked_add(self.window)
    }

    /// The one door every publication goes through: one world of what the
    /// writer holds. A publication never waits for a reader.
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

    /// How many membership builds were made: a build an ask or a window's
    /// end paid, or one a laid snapshot made.
    pub(super) fn builds(&self) -> u64 {
        self.builds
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
