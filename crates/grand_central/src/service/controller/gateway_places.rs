//! What one gateway may take of one worker list.
//!
//! The engine over worker lists decides over a list every gateway shares.
//! A frame is decided for one gateway, and that gateway's view of the list
//! is its own: it cannot dial another gateway's host-local worker, it
//! dials a worker only on a wire they share, and its standing vetoes hold
//! workers back for it alone. [`GatewayPlaces::taken`] states that view as
//! the engine takes it: the places of the list the frame's request may
//! take, and the positions held back (`FrameRequest::held_to`).
//!
//! - **Reach.** A worker one gateway alone dials is a place for that
//!   gateway and for no other.
//! - **Wires.** A gateway that states wires takes the workers that state
//!   one of them. A worker that states none shares none. A gateway that
//!   states none is held to none. The stated set of a worker decides, not
//!   the one wire its object speaks ([`ListReach`]). The workers a
//!   gateway's wires take are counted ([`GatewayPlaces::undialed`]).
//! - **Vetoes.** A standing veto of the gateway on a worker it may take
//!   holds that worker's position back, and holds it for good while the
//!   veto's hold stands ([`StandingVeto`]). A veto on a worker that is
//!   no place says nothing. The store hands the vetoes on the list's own
//!   workers, each by its place: a veto on a worker the list does not
//!   hold never reaches here.
//! - **Remembered joins.** A gateway's vetoes come as one run, whatever
//!   models its vetoed workers serve, and a decision takes the vetoes on
//!   its own list's workers out of it. A deciding thread remembers that
//!   join ([`Joins`], [`GatewayPlaces::taken_under`]): a run's vetoes on
//!   each list it asked under that run, by the gateway and the list. A
//!   decision under the same run over the same list reads what the
//!   thread kept, so it reads no veto on a worker of another list.
//! - **Nothing left.** Where the gateway dials a worker and its wires
//!   take every one, or it hints a subset of 0, the frame is shed under
//!   that stage and the engine is asked nothing ([`Taken::Emptied`]).
//!   Where it dials no worker of the list the engine decides over no
//!   worker ([`Taken::Unreached`]).
//!
//! A veto names its worker by the store's id, and a position is found by
//! it: the list's records state the store's ids
//! ([`FixedFacts::id`](crate::engine::view::FixedFacts::id)). Over records
//! that carry an address's fingerprint no veto finds its worker.
//!
//! Where nothing narrows, a frame pays two tests and no place is stated.
//! Else the places are written once a frame: a cost that grows with the
//! list.

use std::{
    collections::hash_map::Entry,
    mem, ptr,
    sync::{Arc, Weak},
    time::Instant,
};

use rustc_hash::FxHashMap;

use super::wire::Checked;
use crate::{
    engine::{
        decision::{SUBSET_HINT, WIRES},
        masks::{clear_veto_masks, install_veto_masks},
        view::{WireModes, WorkerId},
    },
    service::protocol::frame_ranges::VETOES_MAX,
    store::{
        snapshot::{GatewayVetoes, Kept, PinnedRun, StandingVeto},
        GatewayId,
    },
    worker_host::{reach::ListReach, Members},
};

/// What a frame says of its gateway: who asks, the wires it states, and
/// its subset hint.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Asking {
    pub(crate) gateway: GatewayId,
    /// `None` where the gateway states no wires.
    pub(crate) wires: Option<WireModes>,
    pub(crate) subset: Option<u32>,
}

impl Asking {
    /// What `frame` says of `gateway`, the gateway whose stream carried it.
    pub(crate) fn of(gateway: GatewayId, frame: &Checked) -> Self {
        Self {
            gateway,
            wires: frame.wires(),
            subset: frame.subset(),
        }
    }
}

/// What a gateway may take of one list.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Taken<'a> {
    /// The frame's request is held to these: what its maker's `held_to`
    /// takes, in its order.
    Held(Held<'a>),
    /// The gateway dials a worker of the list and none is left to take:
    /// the frame is shed `NoEndpoints` under this stage,
    /// [`WIRES`] or [`SUBSET_HINT`].
    Emptied(&'static str),
    /// The gateway dials no worker of the list: its decision is one over
    /// no worker, and no stage emptied anything.
    Unreached,
}

/// The places a frame's request may take and the positions held back, each
/// ascending and each position once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held<'a> {
    /// The places of the list the request may take: `None` for every
    /// place.
    pub(crate) places: Option<&'a [u32]>,
    /// The places a standing veto of the gateway holds back.
    pub(crate) stalled: &'a [u32],
    /// Those of `stalled` whose veto no rule lifts.
    pub(crate) held: &'a [u32],
    /// Whether this thread installed O(1) bitsets for `stalled` and `held`.
    pub(crate) masked_bits: bool,
}

/// One deciding thread's buffers for the places of its frames: kept from
/// frame to frame, so a frame that narrows allocates nothing once they
/// have grown.
#[derive(Debug, Default)]
pub(crate) struct GatewayPlaces {
    places: Vec<u32>,
    stalled: Vec<u32>,
    held: Vec<u32>,
    installed_ptr: usize,
    /// What [`Self::undialed`] answers: written by each [`Self::taken`].
    undialed: u64,
}

impl Drop for GatewayPlaces {
    fn drop(&mut self) {
        clear_veto_masks(self.installed_ptr);
    }
}

impl GatewayPlaces {
    /// What `asking` may take of the list whose workers' reach is `reach`,
    /// under the gateway's standing `vetoes` on that list's workers, each
    /// by its worker's place. The workers its wires take are counted for
    /// [`Self::undialed`].
    pub(crate) fn taken<'a>(
        &'a mut self,
        reach: &ListReach,
        asking: Asking,
        vetoes: impl Iterator<Item = StandingVeto>,
    ) -> Taken<'a> {
        self.places.clear();
        if self.installed_ptr != 0 {
            clear_veto_masks(self.installed_ptr);
            self.installed_ptr = 0;
        }
        self.stalled.clear();
        self.held.clear();
        self.undialed = 0;
        let mut narrowed = false;
        if asking.subset == Some(0) || !reach.whole(asking.wires) {
            let dialed = reach.append_places(asking.gateway, asking.wires, &mut self.places);
            if dialed == 0 {
                return Taken::Unreached;
            }
            // A hint of 0 takes every worker ahead of the wires: they
            // have none to take.
            if asking.subset == Some(0) {
                return Taken::Emptied(SUBSET_HINT);
            }
            self.undialed = (dialed - self.places.len()) as u64;
            if self.places.is_empty() {
                return Taken::Emptied(WIRES);
            }
            // The list's host-local workers can all be the asking
            // gateway's own: it then takes every place, and states none.
            narrowed = self.places.len() != reach.worker_count();
        }
        // By `for_each`: the store's read of a run is one pass of its own.
        vetoes.for_each(|StandingVeto { place, held }| {
            debug_assert!((place as usize) < reach.worker_count(), "of the list");
            if narrowed && self.places.binary_search(&place).is_err() {
                return;
            }
            self.stalled.push(place);
            if held {
                self.held.push(place);
            }
        });
        // The vetoes come by worker id, the positions go by place.
        self.stalled.sort_unstable();
        self.held.sort_unstable();
        let masked_bits = !self.stalled.is_empty();
        if masked_bits {
            self.installed_ptr = install_veto_masks(&self.stalled, &self.held);
        }
        Taken::Held(Held {
            places: narrowed.then_some(self.places.as_slice()),
            stalled: &self.stalled,
            held: &self.held,
            masked_bits,
        })
    }

    /// [`Self::taken`] under the asking gateway's `vetoes` as the
    /// decision's world lends them, over `list`: the vetoes that stand at
    /// `now` on the list's workers. A gateway that holds no veto pays one
    /// test here. Under one that holds a veto, a list whose ids are empty
    /// reads no table ([`Self::taken_with_no_ids`]), and any other is read
    /// through the thread's join of its run to the list
    /// ([`Self::remembered`]).
    #[inline]
    pub(crate) fn taken_under<'a>(
        &'a mut self,
        joins: &mut Joins,
        reach: &ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
    ) -> Taken<'a> {
        if vetoes.is_none() {
            return self.taken(reach, asking, std::iter::empty());
        }
        if list.ids.is_empty() {
            return self.taken_with_no_ids(reach, asking);
        }
        self.remembered(joins, reach, asking, vetoes, list, now)
    }

    /// [`Self::taken`] over a list whose ids are empty, for a gateway that
    /// holds a veto: a list that holds no worker, or one where two rows
    /// carry one id
    /// ([`PoolRecords::by_id`](crate::engine::records::PoolRecords::by_id)).
    /// No veto finds a place in it. Every empty list's ids read one
    /// address, which names no join: two of them would share one name
    /// under a gateway, and each ask would make its join again. Out of line
    /// and cold, so the test stays behind the test of no veto: a gateway
    /// that holds none pays nothing for it.
    #[cold]
    #[inline(never)]
    fn taken_with_no_ids<'a>(&'a mut self, reach: &ListReach, asking: Asking) -> Taken<'a> {
        self.taken(reach, asking, std::iter::empty())
    }

    /// [`Self::taken_under`] for a gateway that holds a veto: through the
    /// thread's join of the run `vetoes` to `list`, the one `joins` holds
    /// ([`Joins::held`]) or one made here ([`Joins::keep`]). Out of line: a
    /// decision of a gateway that holds no veto carries no part of it.
    #[inline(never)]
    fn remembered<'a>(
        &'a mut self,
        joins: &mut Joins,
        reach: &ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
    ) -> Taken<'a> {
        let made;
        let kept = match joins.held(asking.gateway, vetoes, list) {
            Some(kept) => kept,
            None => match joins.keep(asking.gateway, vetoes, list) {
                Ok(kept) => kept,
                Err(kept) => {
                    made = kept;
                    &made
                }
            },
        };
        self.taken(reach, asking, kept.standing(now))
    }

    /// How many workers the wires of the last [`Self::taken`]'s gateway
    /// took: the workers it dials that share no wire with it. None under a
    /// hint of 0, and none for a gateway that states no wires.
    pub(crate) fn undialed(&self) -> u64 {
        self.undialed
    }
}

/// One list as a remembered join names it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Listed<'a> {
    /// The generation the list is of: the holder's value that owns the
    /// list, its cell and the ids in it. A list and its ids are cut once a
    /// generation and never written again.
    pub(crate) of: &'a Arc<Members>,
    /// The list's ids in rising order, each beside its place
    /// ([`PoolRecords::by_id`](crate::engine::records::PoolRecords::by_id)).
    pub(crate) ids: &'a [(WorkerId, u32)],
}

/// The most joins one thread's table holds, over every gateway: one list
/// for each gateway a controller admits
/// ([`PRESENT_MAX`](super::session::PRESENT_MAX)), or 64 lists for each of
/// 64 gateways.
const JOINS: usize = 4_096;

/// The most vetoes one thread's table holds, in the runs it holds and in
/// its joins: the runs of 4,096 gateways that hold 64 vetoes each, or of
/// 64 gateways at their ceiling
/// ([`VETOES_MAX`]).
const VETOES: usize = 1 << 18;

/// A gateway's run and a join that keeps every veto of it fit the bound
/// alone: no join is past it for good.
const _: () = assert!(2 * VETOES_MAX <= VETOES);

/// What names a join in a thread's table: its gateway, and the address of
/// its list's ids ([`Listed::ids`]).
type Named = (GatewayId, usize);

/// The joins one deciding thread remembers: one table a thread, for every
/// list its frames read.
///
/// **What a join is.** A world lends a gateway's vetoes as one run, by
/// worker id, and a decision reads the vetoes on its own list's workers:
/// the run joined to the list's ids
/// ([`GatewayVetoes::standing_among`]). That join costs a step for each
/// veto of the run or each id of the list, whatever list the vetoed
/// workers stand in. Its answer is a function of two values that never
/// change: a published run ([`PinnedRun`]), and a list's ids, which the
/// holder cuts once a generation ([`Listed::of`]). So the thread keeps the
/// answer, a veto's place and its two ends ([`Kept`]), and reads whether
/// each veto stands at its own decision's instant.
///
/// **What names a join.** The gateway, its run, and the list. The table
/// holds each join by its gateway and the address of the list's ids,
/// beside the address of the run it was made under and a weak hold of the
/// list's generation. It holds that run too, once for all the joins made
/// under it ([`Hold`]). A hold keeps an allocation's address from being
/// given again, so an address read equal is the same run, and the same
/// generation. The ids stand in the generation's own value for as long as
/// it lives, so the same address under the same generation is the same
/// ids. The hold of a generation is weak: the table keeps no worker
/// alive. A decision under another run of the gateway, one in flight
/// under an older world among them, is answered by its own run: its join
/// is made, and takes the place of the one its name stood for.
///
/// **What a decision pays.** One that finds its join reads one entry by
/// its key and writes no shared word: no count of a hold moves. One that
/// finds none makes the join as before and writes it where its name
/// stood, or as one more. A gateway that holds no veto never comes here.
///
/// **The bound.** At most [`JOINS`] joins and [`VETOES`] vetoes. A join
/// that finds no room lets one other go ([`Self::evict`]), and where that
/// leaves no room either it is answered and not kept. Such a decision
/// pays the join and a few entries written: nothing here walks the table.
/// What a thread's table holds at the bound, in bytes: its entries, under
/// 1 MiB; its vetoes at 40 bytes each, 10 MiB; and the value of each
/// generation it names that fell since, under 1 KiB each and 3 MiB and
/// 64 KiB in all. A run costs the table no byte while the store publishes
/// it, and a generation none while it stands. A run the store let go stays
/// for as long as a join made under it: until that join's list is asked
/// under a later run, or the join is let go.
#[derive(Debug, Default)]
pub(crate) struct Joins {
    joins: FxHashMap<Named, Join>,
    /// The name of each join the table holds, in no order: where
    /// [`Self::evict`] finds the one to go.
    names: Vec<Named>,
    /// Each run a join of the table was made under, by its address.
    runs: FxHashMap<usize, Hold>,
    /// How many joins the table let go for room.
    let_go: u64,
    /// How many vetoes the table holds: those of the runs it holds and
    /// those its joins keep.
    vetoes: usize,
    most: Most,
    /// How many joins the table made: one for each decision that found
    /// none.
    #[cfg(test)]
    made: u64,
}

/// The most joins and the most vetoes a table holds: [`JOINS`] and
/// [`VETOES`] in every table a controller makes.
#[derive(Clone, Copy, Debug)]
struct Most(usize, usize);

impl Default for Most {
    fn default() -> Self {
        Self(JOINS, VETOES)
    }
}

/// One run as a thread holds it, for the joins it made under it.
#[derive(Debug)]
struct Hold {
    run: PinnedRun,
    /// How many joins the table holds that were made under the run.
    joins: u32,
}

/// One run's vetoes on one list's workers.
#[derive(Debug)]
struct Join {
    /// The address of the run the join was made under, which the table
    /// holds for as long as the join ([`Hold`]).
    run: usize,
    /// The generation the list is of.
    of: Weak<Members>,
    kept: Kept,
}

impl Joins {
    /// The join of `gateway`'s run `vetoes` to `list`, where the table
    /// holds it: made under that run, to that generation's ids. It reads
    /// one entry by its key and writes no word.
    fn held(
        &self,
        gateway: GatewayId,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
    ) -> Option<&Kept> {
        let join = self.joins.get(&(gateway, list.ids.as_ptr().addr()))?;
        let held = join.run == vetoes.address() && ptr::eq(join.of.as_ptr(), Arc::as_ptr(list.of));
        debug_assert!(!held || join.kept == vetoes.kept_among(list.ids));
        held.then_some(&join.kept)
    }

    /// Makes the join of `gateway`'s run `vetoes` to `list`
    /// ([`GatewayVetoes::kept_among`]), keeps it and hands it back. `Err`
    /// with the join where the table has no room for it behind one
    /// eviction: it is answered and not kept.
    #[cold]
    #[inline(never)]
    fn keep(
        &mut self,
        gateway: GatewayId,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
    ) -> Result<&Kept, Kept> {
        #[cfg(test)]
        {
            self.made += 1;
        }
        let named = (gateway, list.ids.as_ptr().addr());
        let made = vetoes.kept_among(list.ids);
        if self.short_of(named, vetoes, &made) {
            self.evict();
            if self.short_of(named, vetoes, &made) {
                return Err(made);
            }
        }
        let run = vetoes.address();
        match self.runs.entry(run) {
            Entry::Occupied(mut hold) => hold.get_mut().joins += 1,
            Entry::Vacant(free) => {
                let Some(run) = vetoes.pinned() else {
                    return Err(made);
                };
                self.vetoes += run.len();
                free.insert(Hold { run, joins: 1 });
            }
        }
        let join = Join {
            run,
            of: Arc::downgrade(list.of),
            kept: made,
        };
        self.vetoes += join.kept.len();
        Ok(match self.joins.entry(named) {
            // The name stood for a join made under another run, or to the
            // ids of a generation that fell.
            Entry::Occupied(mut was) => {
                let gone = mem::replace(was.get_mut(), join);
                Self::left(&mut self.runs, &mut self.vetoes, &gone);
                &was.into_mut().kept
            }
            Entry::Vacant(free) => {
                self.names.push(named);
                &free.insert(join).kept
            }
        })
    }

    /// Takes `join`, which left the table, out of its counts: its vetoes,
    /// and with the last join made under its run the hold of that run.
    fn left(runs: &mut FxHashMap<usize, Hold>, vetoes: &mut usize, join: &Join) {
        *vetoes -= join.kept.len();
        if let Entry::Occupied(mut hold) = runs.entry(join.run) {
            hold.get_mut().joins -= 1;
            if hold.get().joins == 0 {
                *vetoes -= hold.remove().run.len();
            }
        }
    }

    /// Whether the table is short of room for `made` under the name
    /// `named`: at its most joins where the name is new to it, or past its
    /// most vetoes with the join's and its run's. The run counts where the
    /// table holds it for no join yet. What the name stood for goes as
    /// this one comes: its join, and that join's run where no other join
    /// was made under it.
    fn short_of(&self, named: Named, vetoes: GatewayVetoes<'_>, made: &Kept) -> bool {
        let Most(joins, most) = self.most;
        // Far from both bounds no entry is read.
        if self.joins.len() < joins && self.vetoes + vetoes.len() + made.len() <= most {
            return false;
        }
        let run = vetoes.address();
        let comes = self.runs.get(&run).map_or(vetoes.len(), |_| 0);
        let was = self.joins.get(&named);
        let goes = was.map_or(0, |was| {
            let hold = self.runs.get(&was.run);
            let last = hold.filter(|hold| hold.joins == 1 && was.run != run);
            was.kept.len() + last.map_or(0, |hold| hold.run.len())
        });
        (was.is_none() && self.joins.len() >= joins)
            || self.vetoes + comes + made.len() > most + goes
    }

    /// Lets one join go, and with the last join made under a run the hold
    /// of that run. Each eviction takes the name a fixed stride further
    /// through the names, the golden ratio's part of them: the join that
    /// came last is not the next to go, and no round of asks keeps step
    /// with it.
    fn evict(&mut self) {
        self.let_go += 1;
        let stride = self.let_go.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        let at = ((stride * self.names.len() as u64) >> 32) as usize;
        if at >= self.names.len() {
            return;
        }
        let named = self.names.swap_remove(at);
        if let Some(join) = self.joins.remove(&named) {
            Self::left(&mut self.runs, &mut self.vetoes, &join);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/gateway_places/tests.rs"]
mod tests;
