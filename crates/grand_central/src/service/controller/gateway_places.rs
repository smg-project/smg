//! What one gateway may take of one worker list; a veto names its worker by the store's id, so over
//! records that carry an address's fingerprint none finds its worker.

use std::{
    collections::hash_map::Entry,
    mem, ptr,
    sync::{Arc, Weak},
    time::Instant,
};

use rustc_hash::FxHashMap;

use super::wire::Checked;
use crate::{
    engine::view::{WireModes, WorkerId},
    service::protocol::frame_ranges::VETOES_MAX,
    store::{
        snapshot::{GatewayVetoes, Kept, PinnedRun, StandingVeto},
        GatewayId,
    },
    worker_host::{
        reach::{stride_pick, ListReach, Projected, WIRE_SETS},
        Members,
    },
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Asking {
    pub(crate) gateway: GatewayId,
    /// `None` where the gateway states no wires.
    pub(crate) wires: Option<WireModes>,
    pub(crate) subset: Option<u32>,
}

impl Asking {
    pub(crate) fn of(gateway: GatewayId, frame: &Checked) -> Self {
        Self {
            gateway,
            wires: frame.wires(),
            subset: frame.subset(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Taken<'a> {
    Held(Held<'a>),
    Emptied(&'static str),
    Unreached,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held<'a> {
    /// `None` for every place.
    pub(crate) places: Option<&'a [u32]>,
    pub(crate) stalled: &'a [u32],
    pub(crate) held: &'a [u32],
}

#[derive(Debug, Default)]
pub(crate) struct GatewayPlaces {
    cached: Option<Arc<[u32]>>,
    stalled: Vec<u32>,
    held: Vec<u32>,
    undialed: u64,
}

fn project_places<'a>(
    cached: &'a mut Option<Arc<[u32]>>,
    undialed: &mut u64,
    reach: &'a ListReach,
    asking: Asking,
) -> Result<Option<&'a [u32]>, Taken<'a>> {
    (*cached, *undialed) = (None, 0);
    match reach.project(asking.gateway, asking.wires, asking.subset, cached) {
        Projected::Unreached => Err(Taken::Unreached),
        Projected::Emptied(stage, n) => {
            *undialed = n;
            Err(Taken::Emptied(stage))
        }
        Projected::Whole => Ok(None),
        Projected::Narrowed(places, n) => {
            *undialed = n;
            Ok(Some(places))
        }
    }
}

impl GatewayPlaces {
    pub(crate) fn taken<'a>(
        &'a mut self,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: impl Iterator<Item = StandingVeto>,
    ) -> Taken<'a> {
        self.stalled.clear();
        self.held.clear();
        let places = match project_places(&mut self.cached, &mut self.undialed, reach, asking) {
            Ok(places) => places,
            Err(early) => return early,
        };
        let narrowed = places.is_some();
        vetoes.for_each(|StandingVeto { place, held }| {
            debug_assert!((place as usize) < reach.worker_count(), "of the list");
            if narrowed && !reach.takes(place, asking.gateway, asking.wires) {
                return;
            }
            self.stalled.push(place);
            if held {
                self.held.push(place);
            }
        });
        // The vetoes come by worker id, the positions go by place.
        self.stalled.sort_unstable();
        self.stalled.dedup();
        self.held.sort_unstable();
        self.held.dedup();
        Taken::Held(Held {
            places,
            stalled: &self.stalled,
            held: &self.held,
        })
    }

    #[inline]
    pub(crate) fn taken_under<'a>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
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

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold-path cached veto projection merging caller-supplied tried worker positions"
    )]
    pub(crate) fn taken_under_with_held<'a>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
        extra_held: impl Iterator<Item = u32>,
    ) -> Taken<'a> {
        if vetoes.is_none() || list.ids.is_empty() {
            return self.taken(
                reach,
                asking,
                extra_held.map(|place| StandingVeto { place, held: true }),
            );
        }
        self.remembered_with_held(joins, reach, asking, vetoes, list, now, extra_held)
    }

    /// Empty ids all read one address, which names no join: two lists would share a name and each
    /// ask would make its join again.
    #[cold]
    #[inline(never)]
    fn taken_with_no_ids<'a>(&'a mut self, reach: &'a ListReach, asking: Asking) -> Taken<'a> {
        self.taken(reach, asking, std::iter::empty())
    }

    #[inline(never)]
    fn remembered<'a>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
    ) -> Taken<'a> {
        let places = match fill_remembered(
            &mut self.cached,
            &mut self.undialed,
            &mut self.stalled,
            &mut self.held,
            joins,
            reach,
            asking,
            vetoes,
            list,
            now,
        ) {
            Ok(places) => places,
            Err(early) => return early,
        };
        Taken::Held(Held {
            places,
            stalled: &self.stalled,
            held: &self.held,
        })
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold-path helper reusing cached join projection before appending held positions"
    )]
    fn remembered_with_held<'a>(
        &'a mut self,
        joins: &mut Joins,
        reach: &'a ListReach,
        asking: Asking,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        now: Instant,
        extra_held: impl Iterator<Item = u32>,
    ) -> Taken<'a> {
        let places = match fill_remembered(
            &mut self.cached,
            &mut self.undialed,
            &mut self.stalled,
            &mut self.held,
            joins,
            reach,
            asking,
            vetoes,
            list,
            now,
        ) {
            Ok(places) => places,
            Err(early) => return early,
        };
        let narrowed = places.is_some();
        let before = self.held.len();
        for place in extra_held {
            debug_assert!((place as usize) < reach.worker_count(), "of the list");
            if narrowed && !reach.takes(place, asking.gateway, asking.wires) {
                continue;
            }
            self.stalled.push(place);
            self.held.push(place);
        }
        if self.held.len() != before {
            self.stalled.sort_unstable();
            self.stalled.dedup();
            self.held.sort_unstable();
            self.held.dedup();
        }
        Taken::Held(Held {
            places,
            stalled: &self.stalled,
            held: &self.held,
        })
    }

    pub(crate) fn undialed(&self) -> u64 {
        self.undialed
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "splits GatewayPlaces borrows so callers can append held positions while holding places"
)]
fn fill_remembered<'a>(
    cached: &'a mut Option<Arc<[u32]>>,
    undialed: &mut u64,
    stalled: &mut Vec<u32>,
    held_out: &mut Vec<u32>,
    joins: &mut Joins,
    reach: &'a ListReach,
    asking: Asking,
    vetoes: GatewayVetoes<'_>,
    list: Listed<'_>,
    now: Instant,
) -> Result<Option<&'a [u32]>, Taken<'a>> {
    stalled.clear();
    held_out.clear();
    let places = project_places(cached, undialed, reach, asking)?;
    let narrowed = places.is_some();
    let tag = usize::from(narrowed) * asking.wires.map_or(0, |w| usize::from(w.bits()));
    debug_assert_eq!(list.ids.as_ptr().addr() & (usize::from(WIRE_SETS) - 1), 0);
    debug_assert!(!narrowed || asking.wires != Some(WireModes::NONE));
    let made;
    let kept = match joins.held(asking.gateway, tag, places, vetoes, list) {
        Some(kept) => kept,
        None => match joins.keep(asking.gateway, tag, vetoes, list, |p| {
            !narrowed || reach.takes(p, asking.gateway, asking.wires)
        }) {
            Ok(kept) => kept,
            Err(kept) => {
                made = kept;
                &made
            }
        },
    };
    for StandingVeto { place, held } in kept.standing(now) {
        stalled.push(place);
        if held {
            held_out.push(place);
        }
    }
    debug_assert!(stalled.is_sorted() && held_out.is_sorted());
    Ok(places)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Listed<'a> {
    pub(crate) of: &'a Arc<Members>,
    pub(crate) ids: &'a [(WorkerId, u32)],
}

const JOINS: usize = 4_096;

const VETOES: usize = 1 << 18;

const _: () = assert!(2 * VETOES_MAX <= VETOES);

const _: () = assert!(align_of::<(WorkerId, u32)>() >= WIRE_SETS as usize);

type Named = (GatewayId, usize);

/// A join is named by gateway and the address of the list's ids, which can recur; it is read only
/// under the same run and generation, whose addresses the table's hold of the run and the join's
/// weak hold keep from reuse.
#[derive(Debug, Default)]
pub(crate) struct Joins {
    joins: FxHashMap<Named, Join>,
    names: Vec<Named>,
    runs: FxHashMap<usize, Hold>,
    let_go: u64,
    vetoes: usize,
    most: Most,
    #[cfg(test)]
    made: u64,
}

#[derive(Clone, Copy, Debug)]
struct Most(usize, usize);

impl Default for Most {
    fn default() -> Self {
        Self(JOINS, VETOES)
    }
}

#[derive(Debug)]
struct Hold {
    run: PinnedRun,
    joins: u32,
}

#[derive(Debug)]
struct Join {
    run: usize,
    of: Weak<Members>,
    kept: Kept,
}

impl Joins {
    fn held(
        &self,
        gateway: GatewayId,
        tag: usize,
        places: Option<&[u32]>,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
    ) -> Option<&Kept> {
        let join = self.joins.get(&(gateway, list.ids.as_ptr().addr() | tag))?;
        let held = join.run == vetoes.address() && ptr::eq(join.of.as_ptr(), Arc::as_ptr(list.of));
        debug_assert!(
            !held
                || join.kept
                    == vetoes.kept_among(list.ids, |p| {
                        places.is_none_or(|places| places.binary_search(&p).is_ok())
                    }),
            "a held join equals one made now"
        );
        held.then_some(&join.kept)
    }

    /// `Err` with the join where the table has no room for it behind one eviction: it is answered
    /// and not kept.
    #[cold]
    #[inline(never)]
    fn keep(
        &mut self,
        gateway: GatewayId,
        tag: usize,
        vetoes: GatewayVetoes<'_>,
        list: Listed<'_>,
        takes: impl Fn(u32) -> bool,
    ) -> Result<&Kept, Kept> {
        #[cfg(test)]
        {
            self.made += 1;
        }
        let named = (gateway, list.ids.as_ptr().addr() | tag);
        let made = vetoes.kept_among(list.ids, takes);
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

    fn left(runs: &mut FxHashMap<usize, Hold>, vetoes: &mut usize, join: &Join) {
        *vetoes -= join.kept.len();
        if let Entry::Occupied(mut hold) = runs.entry(join.run) {
            hold.get_mut().joins -= 1;
            if hold.get().joins == 0 {
                *vetoes -= hold.remove().run.len();
            }
        }
    }

    fn short_of(&self, named: Named, vetoes: GatewayVetoes<'_>, made: &Kept) -> bool {
        let Most(joins, most) = self.most;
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

    fn evict(&mut self) {
        if self.names.is_empty() {
            return;
        }
        let at = stride_pick(&mut self.let_go, self.names.len());
        let named = self.names.swap_remove(at);
        if let Some(join) = self.joins.remove(&named) {
            Self::left(&mut self.runs, &mut self.vetoes, &join);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/gateway_places/tests.rs"]
mod tests;
