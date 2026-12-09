//! The turns of a band's tenants: the queue order `tenant-fair`.
//!
//! An entry whose queue says `order: tenant-fair` gives the turns of each of
//! its bands to tenants in a ring. A tenant that waits stands in its band's
//! ring once, with a line of its tickets in the order they arrived. The
//! next tenant whose earliest ticket fits takes one turn and goes to the
//! ring's back. A tenant whose earliest ticket does not fit keeps its
//! place. The requests that state no tenant share one line, under the
//! fingerprint 0, and that line takes turns as one tenant: a caller gains
//! no turn by leaving its tenant out.
//!
//! A ring stands beside its band's order of arrival, which the caps, the
//! ageing and a starved ticket's turn still read. A ticket's record keeps
//! no tenant: the rings keep the tenant of each ticket they hold, so a
//! ticket of any other order grows by nothing.
//!
//! The rings are no truth of who waits: the order of arrival and the
//! records are. A ticket leaves its line where it leaves the order by its
//! key: at a turn of the ring, a starved turn, and where it leaves the
//! file. One that takes its turn as the order's first ticket, by its
//! arrival, tells the rings nothing, so that no turn of another order
//! pays for them. A turn by arrival behind a pass goes so, and every
//! turn of a pool with no worker. The ticket's line keeps it until
//! a pass meets it at the line's front and drops it. The rings hold fewer
//! than twice the tickets that wait: past that, a filing has them drop
//! every ticket that waits no more ([`Order::join_line`]).

use std::{
    cmp::Reverse,
    collections::{btree_map, hash_map, BTreeMap, VecDeque},
    ops::Bound,
    time::Instant,
};

use rustc_hash::FxHashMap;

use super::{
    order::{Asks, Chooses, Key, Look, Order, REACH},
    Room, Stands, Ticket,
};

/// One tenant's waiting tickets of one band, by their numbers: the order
/// the band's own order of arrival keeps them in.
#[derive(Debug)]
struct Line {
    /// The tenant's fingerprint: 0 for the requests that state none.
    tenant: u64,
    /// Its earliest ticket: the one a pass looks at.
    first: u64,
    /// The tickets behind it, the earliest first. A tenant that waits with
    /// one ticket allocates nothing.
    rest: VecDeque<u64>,
}

impl Line {
    /// Files ticket `id` where its number stands. A new ticket's number is
    /// the highest, so it goes to the back. A number that an older leader
    /// minted stands ahead of this leader's own, as in the band's order.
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
}

/// The rings of one order: the waiting tickets of each of its bands that
/// says `tenant-fair`, by tenant.
#[derive(Debug, Default)]
pub(super) struct Rings {
    /// Each band's ring: its tenants' lines in the order of their turns.
    /// A line stands under its band and its place, the count at which its
    /// tenant joined the ring's back, and a band's lowest place takes its
    /// next turn.
    lines: BTreeMap<(i32, u64), Line>,
    /// Each waiting tenant's place in a band's ring, by the band and the
    /// tenant's fingerprint.
    places: FxHashMap<(i32, u64), u64>,
    /// The tenant of each ticket a ring holds, by the ticket's number:
    /// what a ticket that leaves is found by.
    tenants: FxHashMap<u64, u64>,
    /// How many times a tenant joined a ring's back.
    joined: u64,
    /// The latest issue of a ticket that joined a line, by its band. A
    /// ticket filed under the word behind it in that band counts its wait
    /// from no earlier ([`Self::issued`]). A band's own: no pass asks one
    /// band's ticket for another band's age. A band whose ring holds no
    /// line goes where another band's first ticket joins
    /// ([`Self::first_issued`]).
    latest: BTreeMap<i32, Instant>,
}

impl Rings {
    /// How many tickets the rings hold: an order holds them under twice
    /// its waiting tickets ([`Order::join_line`]).
    pub(super) fn len(&self) -> usize {
        self.tenants.len()
    }

    /// Whether the rings hold no ticket: an order drops such rings at a
    /// pushed document ([`Order::keep_waiting`]).
    pub(super) fn is_empty(&self) -> bool {
        self.tenants.is_empty()
    }

    /// Whether the ring of `band` holds a line: one search.
    pub(super) fn holds(&self, band: i32) -> bool {
        Self::any_of(&self.lines, band)
    }

    /// Whether `lines` holds a line of the ring of `band`: one search.
    fn any_of(lines: &BTreeMap<(i32, u64), Line>, band: i32) -> bool {
        let ring = (band, u64::MIN)..=(band, u64::MAX);
        lines.range(ring).next().is_some()
    }

    /// Whether the ticket of number `id` stands in a line: one lookup.
    #[inline(always)]
    pub(super) fn lined(&self, id: u64) -> bool {
        self.tenants.contains_key(&id)
    }

    /// The latest issue of a ticket that joined a line of `band`, where
    /// it is later than `issued`: what a ticket of that band whose filing
    /// left it the issue `issued` counts its wait from. Two requests that
    /// file at once read their clocks ahead of the file's lock, so the
    /// later filing may bear the earlier instant. That issue is an
    /// instant that a request filed ahead of it in its band read: no
    /// later than its own filing. A line of another band raises nothing.
    #[inline(always)]
    pub(super) fn later_than(&self, band: i32, issued: Instant) -> Option<Instant> {
        let latest = self.latest.get(&band).copied();
        latest.filter(|&latest| latest > issued)
    }

    /// The issue of a ticket of `band` that joined a line, where it is
    /// later than `issued`, the issue that its filing left it
    /// ([`Self::later_than`]). The ticket's issue is its band's latest
    /// from here. So the issues of a band's tickets in lines never go
    /// back in the order of their filings: one lookup by the band a
    /// filing, and no search of the band's arrivals.
    #[inline(always)]
    pub(super) fn issued(&mut self, band: i32, issued: Instant) -> Option<Instant> {
        let Some(latest) = self.latest.get_mut(&band) else {
            self.first_issued(band, issued);
            return None;
        };
        if *latest > issued {
            return Some(*latest);
        }
        *latest = issued;
        None
    }

    /// Keeps `issued` as the latest issue of `band`, which had none.
    /// Every band whose ring holds no line goes first: no ticket of it
    /// waits in a line, so no filing is raised to its issue. The rings so
    /// keep a latest issue for the bands that held a line at a band's
    /// first filing, and for that band: no more of them than lines
    /// stood, whatever bands the tickets came in.
    ///
    /// Out of line: a band's later filings find its issue by one lookup.
    #[cold]
    #[inline(never)]
    fn first_issued(&mut self, band: i32, issued: Instant) {
        let lines = &self.lines;
        self.latest.retain(|&of, _| Self::any_of(lines, of));
        self.latest.insert(band, issued);
    }

    /// Only the tickets that `waits` names stay, each by its band and its
    /// number: every other one leaves its line ([`Self::leave`]). The
    /// rings hear nothing of a turn by arrival, so an order has them drop
    /// what waits no more. No tenant moves by it. The count of joins goes
    /// on, so a place is still over 0.
    pub(super) fn keep(&mut self, waits: impl Fn(i32, u64) -> bool) {
        let mut gone = Vec::new();
        for (&(band, _), line) in &self.lines {
            let held = std::iter::once(line.first).chain(line.rest.iter().copied());
            gone.extend(held.filter(|&id| !waits(band, id)).map(|id| (band, id)));
        }
        for (band, id) in gone {
            self.leave(band, id);
        }
    }

    /// Files ticket `id` of `tenant` in its tenant's line of `band`. A
    /// tenant that held no ticket of the band joins the ring's back.
    pub(super) fn file(&mut self, band: i32, id: u64, tenant: u64) {
        let hash_map::Entry::Vacant(unfiled) = self.tenants.entry(id) else {
            return;
        };
        unfiled.insert(tenant);
        let place = *self.places.entry((band, tenant)).or_insert_with(|| {
            self.joined += 1;
            self.joined
        });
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

    /// Takes ticket `id` of `band` out of its tenant's line, wherever it
    /// stands there. Its tenant keeps its place with a ticket left, and
    /// leaves the ring with none. No tenant moves by it: a tenant goes to
    /// the ring's back by a turn of the ring alone ([`Self::back`]), and
    /// not where its ticket's turn came starved, its host gave the ticket
    /// up, or the ticket waited its longest. A ticket that stands in no
    /// line leaves none: one lookup.
    pub(super) fn leave(&mut self, band: i32, id: u64) {
        let Some(tenant) = self.tenants.remove(&id) else {
            return;
        };
        let hash_map::Entry::Occupied(place) = self.places.entry((band, tenant)) else {
            return;
        };
        let btree_map::Entry::Occupied(mut line) = self.lines.entry((band, *place.get())) else {
            return;
        };
        if !line.get_mut().leave(id) {
            line.remove();
            place.remove();
        }
    }

    /// Sends the line at `place` of the ring of `band` to the ring's back:
    /// a ticket of it took a turn by the ring. Answers whether a line
    /// went. A tenant that left the ring with that ticket stands nowhere,
    /// and joins the back with its next one.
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

    /// Reads the lines of the ring of `band` that stand behind `after`
    /// into `ahead`, in the ring's order: each one's place and its
    /// earliest ticket. Answers how many it read. Every place is over 0,
    /// so a read behind 0 starts at the ring's front.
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

/// One pass of `tenant-fair` over a band: where it stands in the band's
/// ring. The pass goes down the ring once, a look at each tenant's
/// earliest ticket. A tenant that took a turn stands at the ring's back,
/// where the pass comes to it again. The pass ends at the ring's end, or
/// once 32 tenants gave no turn ([`REACH`]).
pub(super) struct TenantFair {
    /// The ring's next lines, read ahead of their looks: each one's place
    /// and its earliest ticket. One read serves the looks at all of them.
    ahead: [(u64, u64); REACH],
    /// How many lines `ahead` holds.
    held: usize,
    /// How many of those the pass looked at.
    at: usize,
    /// The place of the last line the pass looked at: the ring is read on
    /// behind it.
    after: u64,
    /// How many tenants gave no turn: each one's earliest ticket did not
    /// fit, or lost its room. The pass looks at none of them again.
    passed: usize,
    /// Whether a line may stand behind the last one read: the read came
    /// back full, or a tenant went to the ring's back since.
    more: bool,
}

impl Chooses for TenantFair {
    /// The ring's pass goes ahead of the band's earliest ticket: that
    /// ticket is its tenant's, and goes where the pass comes to that
    /// tenant. Behind a pass that ended short of it, the road that gives
    /// such an order's turns tries it by its arrival
    /// ([`super::File::turns_ahead`]).
    const EVERY_TURN: bool = true;

    /// Nothing of the ring is read here: the first look reads its front.
    /// A pass starts where the band's earliest ticket stands in a line
    /// ([`Self::held_back`]).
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

    /// The band's earliest ticket is asked whether it stands in a line.
    /// While one that stands in none is the band's earliest, the ring
    /// gives no turn, and that ticket goes by its arrival: it may have
    /// waited less than the one behind it ([`Order::join_line`]), and the
    /// pass asks the earliest ticket alone its age. A turn of the ring
    /// that took the band's earliest ticket may leave such a ticket
    /// first: the pass ends there, and is owed again behind that ticket's
    /// own turn. Behind any other turn the earliest ticket is the one
    /// that was asked, and nothing is looked up.
    #[inline(always)]
    fn held_back(
        order: &Order,
        _: &FxHashMap<u64, Ticket>,
        band: i32,
        behind: Option<&Key>,
    ) -> bool {
        let first = order.first_behind(band, behind);
        first.is_some_and(|at| !order.in_line(at))
    }

    /// The earliest ticket of the ring's next tenant, where its part
    /// would fit: a look ([`Room::candidate`]), which writes no sum. A
    /// tenant whose ticket would not fit is passed, and keeps its place.
    ///
    /// A ticket that does not fit is looked at once a pass: no room opens
    /// while the pass books. So each look consumes a ticket: it takes its
    /// turn, or it counts among the 32 that end the pass, and the looks of
    /// a pass are its turns and 32 more at the most. A lone tenant takes
    /// each turn that its tickets fit, as a band's first tickets do under
    /// `fifo`.
    ///
    /// A line's earliest ticket may wait no more: its turn came by
    /// arrival, as the order's first ticket, which tells the rings
    /// nothing ([`Order::leave_first`]). The record says so, or no
    /// record stands.
    /// Such a ticket is no candidate. The pass has the order drop it
    /// ([`Look::Gone`]), counts it among the 32, and reads the ring again
    /// at its line, whose next ticket then stands at the front.
    #[inline(always)]
    fn next<'t>(
        &mut self,
        order: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        (band, ..): Asks,
    ) -> Look<'t> {
        if self.at == self.held {
            // The lines read are all looked at: the ring is read on, for
            // as many tenants as may still give no turn.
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
            // The ring is read again from the line's own place: what was
            // read ahead stands behind a line that just changed.
            self.passed += 1;
            self.after = place.saturating_sub(1);
            (self.at, self.held, self.more) = (0, 0, true);
            return Look::Gone((Reverse(band), id));
        };
        // Judged under its band's own ceiling, as its turn would judge it.
        if room.candidate(ticket.part, ticket.pools, band) {
            return Look::Take((Reverse(band), id), ticket);
        }
        self.passed += 1;
        Look::Past
    }

    /// A ticket that took its turn sends its tenant to the ring's back,
    /// where the pass comes to it again with its next ticket. One whose
    /// part did not book keeps its tenant's place, and the pass is past
    /// it: the room its look saw went to another request.
    #[inline(always)]
    fn went(&mut self, order: &mut Order, (Reverse(band), _): Key, booked: bool) {
        if !booked {
            self.passed += 1;
        } else if self.at == self.held && !self.more {
            // The ring's last line stands at its back already: it keeps
            // its place, and the next read starts at it.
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
