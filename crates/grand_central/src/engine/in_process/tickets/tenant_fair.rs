//! The queue order `tenant-fair`: each band's turns go to tenants in a ring, and requests with no
//! tenant share one line under fingerprint 0. Every way a ticket leaves the order also removes it
//! from its tenant's line.

use std::{
    cmp::Reverse,
    collections::{btree_map, hash_map, BTreeMap, BTreeSet, VecDeque},
    ops::Bound,
};

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Move, Order, REACH},
    Room, Stands, Ticket,
};

#[derive(Debug)]
struct Line {
    /// The tenant's fingerprint: 0 for the requests that state none.
    tenant: u64,
    first: u64,
    rest: VecDeque<u64>,
}

impl Line {
    fn file(&mut self, id: u64) {
        if id < self.first {
            self.rest.push_front(std::mem::replace(&mut self.first, id));
        } else if self.rest.back().is_none_or(|&last| last < id) {
            self.rest.push_back(id);
        } else if let Err(at) = self.rest.binary_search(&id) {
            self.rest.insert(at, id);
        }
    }

    /// Takes ticket `id` out: whether a ticket is left in the line.
    fn leave(&mut self, id: u64) -> bool {
        if id != self.first {
            if let Ok(at) = self.rest.binary_search(&id) {
                self.rest.remove(at);
            }
            return true;
        }
        let next = self.rest.pop_front();
        self.first = next.unwrap_or(self.first);
        next.is_some()
    }

    fn of(tenant: u64, ids: Vec<u64>) -> Option<Self> {
        let mut rest = VecDeque::from(ids);
        let first = rest.pop_front()?;
        if rest.is_empty() {
            rest = VecDeque::new();
        }
        Some(Self {
            tenant,
            first,
            rest,
        })
    }

    /// Files the tickets of `ids`, sorted, where their numbers stand.
    #[expect(
        clippy::stable_sort_primitive,
        reason = "the stable sort merges the two sorted runs in linear time"
    )]
    fn file_all(&mut self, ids: &[u64]) {
        let mut held = std::mem::take(&mut self.rest);
        held.push_front(self.first);
        let mut held = Vec::from(held);
        held.extend_from_slice(ids);
        held.sort();
        if let Some(line) = Self::of(self.tenant, held) {
            *self = line;
        }
    }

    /// Takes the tickets of `ids`, sorted, out: whether a ticket is left.
    fn leave_all(&mut self, ids: &[u64]) -> bool {
        let mut at = 0;
        self.rest.retain(|&id| {
            while ids.get(at).is_some_and(|&gone| gone < id) {
                at += 1;
            }
            ids.get(at) != Some(&id)
        });
        ids.binary_search(&self.first).is_err() || self.leave(self.first)
    }
}

const SPARE_RINGS_CAP: usize = 64;

#[derive(Debug, Default)]
pub(super) struct Rings {
    /// Each band's ring, by band and place (the count at which its tenant joined the ring's back):
    /// a band's lowest place takes its next turn.
    lines: BTreeMap<(i32, u64), Line>,
    places: FxHashMap<(i32, u64), u64>,
    tenants: FxHashMap<u64, u64>,
    ids: BTreeSet<(i32, u64)>,
    joined: u64,
    oversized: bool,
}

impl Rings {
    /// How many waiting tickets the rings hold.
    pub(super) fn len(&self) -> usize {
        self.tenants.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.tenants.is_empty()
    }

    pub(super) fn ahead_of(&self, band: i32, id: u64) -> Option<u64> {
        self.ids
            .range((band, u64::MIN)..(band, id))
            .next_back()
            .map(|&(_, ahead)| ahead)
    }

    #[inline(always)]
    pub(super) fn lined(&self, id: u64) -> bool {
        self.tenants.contains_key(&id)
    }

    pub(super) fn prepare_reuse(&mut self) -> bool {
        let ok = !self.oversized
            && self.tenants.is_empty()
            && self.lines.is_empty()
            && self.places.is_empty()
            && self.ids.is_empty()
            && self.places.capacity() <= SPARE_RINGS_CAP
            && self.tenants.capacity() <= SPARE_RINGS_CAP;
        if ok {
            self.joined = 0;
        }
        ok
    }

    pub(super) fn file(&mut self, band: i32, id: u64, tenant: u64) {
        let hash_map::Entry::Vacant(unfiled) = self.tenants.entry(id) else {
            return;
        };
        unfiled.insert(tenant);
        self.ids.insert((band, id));
        let place = *self.places.entry((band, tenant)).or_insert_with(|| {
            self.joined += 1;
            self.joined
        });
        if self.tenants.capacity() > SPARE_RINGS_CAP || self.places.capacity() > SPARE_RINGS_CAP {
            self.oversized = true;
        }
        self.stand(band, place, id, tenant);
    }

    fn stand(&mut self, band: i32, place: u64, id: u64, tenant: u64) {
        match self.lines.entry((band, place)) {
            btree_map::Entry::Occupied(line) => line.into_mut().file(id),
            btree_map::Entry::Vacant(free) => {
                free.insert(Line {
                    tenant,
                    first: id,
                    rest: VecDeque::new(),
                });
            }
        }
    }

    /// No tenant moves when its ticket leaves; a tenant goes to the ring's back only by a turn of
    /// the ring ([`Self::back`]).
    pub(super) fn leave(&mut self, band: i32, id: u64) {
        if let Some(tenant) = self.tenants.remove(&id) {
            self.ids.remove(&(band, id));
            self.take_out(band, tenant, |line| line.leave(id));
        }
    }

    pub(super) fn leave_all(&mut self, gone: &[(i32, u64)]) {
        let mut leaving: FxHashMap<(i32, u64), Vec<u64>> = FxHashMap::default();
        for &(band, id) in gone {
            if let Some(tenant) = self.tenants.remove(&id) {
                self.ids.remove(&(band, id));
                leaving.entry((band, tenant)).or_default().push(id);
            }
        }
        for ((band, tenant), mut ids) in leaving {
            if !ids.is_sorted() {
                ids.sort_unstable();
            }
            self.take_out(band, tenant, |line| line.leave_all(&ids));
        }
    }

    #[inline(always)]
    fn take_out(&mut self, band: i32, tenant: u64, out: impl FnOnce(&mut Line) -> bool) {
        let hash_map::Entry::Occupied(place) = self.places.entry((band, tenant)) else {
            return;
        };
        let btree_map::Entry::Occupied(mut line) = self.lines.entry((band, *place.get())) else {
            return;
        };
        if !out(line.get_mut()) {
            line.remove();
            place.remove();
        }
    }

    pub(super) fn moved(&mut self, mut moves: Vec<Move>) {
        moves.sort_unstable_by_key(|&(_, id, _)| id);
        let mut leaving: FxHashMap<(i32, u64), Vec<u64>> = FxHashMap::default();
        let mut joining: FxHashMap<(i32, u64), (u64, Vec<u64>)> = FxHashMap::default();
        for (from, id, to) in moves {
            let Some(&tenant) = self.tenants.get(&id) else {
                continue;
            };
            let Some(&stood) = self.places.get(&(from, tenant)) else {
                continue;
            };
            self.ids.remove(&(from, id));
            self.ids.insert((to, id));
            leaving.entry((from, tenant)).or_default().push(id);
            let (place, ids) = joining.entry((to, tenant)).or_insert((stood, Vec::new()));
            *place = stood.min(*place);
            ids.push(id);
        }
        for ((band, tenant), ids) in leaving {
            self.take_out(band, tenant, |line| line.leave_all(&ids));
        }
        for ((band, tenant), (stood, ids)) in joining {
            let place = self.lower(band, tenant, stood);
            match self.lines.entry((band, place)) {
                btree_map::Entry::Occupied(line) => line.into_mut().file_all(&ids),
                btree_map::Entry::Vacant(free) => {
                    if let Some(line) = Line::of(tenant, ids) {
                        free.insert(line);
                    }
                }
            }
        }
    }

    fn lower(&mut self, band: i32, tenant: u64, stood: u64) -> u64 {
        match self.places.entry((band, tenant)) {
            hash_map::Entry::Vacant(free) => {
                let place = *free.insert(stood);
                if self.places.capacity() > SPARE_RINGS_CAP {
                    self.oversized = true;
                }
                place
            }
            hash_map::Entry::Occupied(mut held) => {
                let at = *held.get();
                if at <= stood {
                    return at;
                }
                held.insert(stood);
                if let Some(line) = self.lines.remove(&(band, at)) {
                    self.lines.insert((band, stood), line);
                }
                stood
            }
        }
    }

    pub(super) fn back(&mut self, band: i32, place: u64) -> bool {
        let Some(line) = self.lines.remove(&(band, place)) else {
            return false;
        };
        self.joined += 1;
        if let Some(stands) = self.places.get_mut(&(band, line.tenant)) {
            *stands = self.joined;
        }
        self.lines.insert((band, self.joined), line);
        true
    }

    /// Every place is over 0, so a read behind 0 starts at the ring's front.
    pub(super) fn read(&self, band: i32, after: u64, ahead: &mut [(u64, u64)]) -> usize {
        let behind = (
            Bound::Excluded((band, after)),
            Bound::Included((band, u64::MAX)),
        );
        let mut lines = self.lines.range(behind);
        let mut read = 0;
        while let (Some(kept), Some((&(_, place), line))) = (ahead.get_mut(read), lines.next()) {
            *kept = (place, line.first);
            read += 1;
        }
        read
    }
}

pub(super) struct TenantFair {
    ahead: [(u64, u64); REACH],
    held: usize,
    at: usize,
    after: u64,
    passed: usize,
    more: bool,
}

impl Chooses for TenantFair {
    const EVERY_TURN: bool = true;

    #[inline(always)]
    fn start(_: &Order, _: i32) -> Self {
        Self {
            ahead: [(0, 0); REACH],
            held: 0,
            at: 0,
            after: 0,
            passed: 0,
            more: true,
        }
    }

    #[inline(always)]
    fn held_back(o: &Order, _: &FxHashMap<u64, Ticket>, b: i32, k: Option<&Key>) -> bool {
        o.first_behind(b, k).is_some_and(|at| !o.in_line(at))
    }

    #[inline(always)]
    fn next<'t>(
        &mut self,
        order: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        (band, ..): Asks,
    ) -> Look<'t> {
        if self.at == self.held {
            let left = REACH.saturating_sub(self.passed);
            let Some(ahead) = self.ahead.get_mut(..left) else {
                return Look::End;
            };
            if !self.more || left == 0 {
                return Look::End;
            }
            let rings = order.tenants.as_deref();
            self.held = rings.map_or(0, |rings| rings.read(band, self.after, ahead));
            self.at = 0;
            self.more = self.held == left;
        }
        let Some(&(place, id)) = self.ahead.get(self.at).filter(|_| self.at < self.held) else {
            return Look::End;
        };
        self.at += 1;
        self.after = place;
        let waits = |ticket: &&mut Ticket| ticket.stands == Stands::Waiting && ticket.band == band;
        let Some(ticket) = tickets.get_mut(&id).filter(waits) else {
            self.passed += 1;
            // Read again from this line's own place: the line may stand there with its next ticket.
            self.after = place.saturating_sub(1);
            (self.at, self.held, self.more) = (0, 0, true);
            return Look::Gone((Reverse(band), id));
        };
        if room.candidate(ticket.part, ticket.pools, band) {
            return Look::Take((Reverse(band), id), ticket);
        }
        self.passed += 1;
        Look::Past
    }

    #[inline(always)]
    fn went(&mut self, order: &mut Order, (Reverse(band), _): Key, booked: bool) {
        if !booked {
            self.passed += 1;
        } else if self.at == self.held && !self.more {
            // The ring's last line stands at its back already: it keeps its place, and the next
            // read starts at it.
            self.after = self.after.saturating_sub(1);
            self.more = true;
        } else if let Some(rings) = order.tenants.as_deref_mut() {
            self.more |= rings.back(band, self.after);
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/in_process/tickets/tenant_fair/tests.rs"]
mod tests;
