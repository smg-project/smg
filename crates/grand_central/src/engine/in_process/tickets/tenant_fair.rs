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

/// What a place says beside its count: a turn of the ring sent its tenant
/// there. A place without it is where its tenant joined the ring.
const TURN: u64 = 1;

/// The rings of one order: the waiting tickets of each of its bands that
/// says `tenant-fair`, by tenant.
#[derive(Debug, Default)]
pub(super) struct Rings {
    /// Each band's ring: its tenants' lines in the order of their turns.
    /// A line stands under its band and its place, and a band's lowest
    /// place takes its next turn. A place is twice the count at which its
    /// tenant went to the ring's back, and one more where a turn of the
    /// ring sent it there ([`TURN`]): the count alone orders two places.
    lines: BTreeMap<(i32, u64), Line>,
    /// Each waiting tenant's place in a band's ring, by the band and the
    /// tenant's fingerprint.
    places: FxHashMap<(i32, u64), u64>,
    /// The tenant of each ticket a ring holds, by the ticket's number:
    /// what a ticket that leaves is found by.
    tenants: FxHashMap<u64, u64>,
    /// How many times a tenant went to a ring's back, with a ticket that
    /// joined the ring or by a turn of it: one count for every ring.
    joined: u64,
    /// The turn that a ring's last line took where it stood: its band,
    /// its place and the count at that turn ([`Self::stays`]). The line
    /// takes the place of that count before a place is read beside
    /// another ring's ([`Self::settle`]).
    stayed: Option<(i32, u64, u64)>,
    /// Whether a later document moved a ticket to another queue since the
    /// order last asked ([`Self::met`]): one that stands in a line, or one
    /// that stands in none.
    met: bool,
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
            self.joined << 1
        });
        self.stand(band, place, id, tenant);
    }

    /// Ticket `id` of `tenant` stands in the line at `place` of the ring
    /// of `band`: its tenant's line there, or a new one.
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

    /// Ticket `id` moves from the ring of `from` to the ring of `to`: a
    /// later document gives its request's number another queue
    /// ([`Order::refiled`]). It stands in its tenant's line there, where
    /// its number stands. A tenant that held no ticket of that queue joins
    /// its ring at the place it holds in the ring it leaves, and not at
    /// the back: one count serves every ring, so where two rings meet,
    /// the tenant that went to a ring's back first goes first, and the
    /// tenants of one ring keep the order of their turns. A tenant that
    /// stands in both rings keeps one of its two places
    /// ([`Self::of_both`]), in whatever order the tickets move. Its
    /// tenant keeps its place in the ring it leaves with a ticket left
    /// there.
    ///
    /// A ring's last line may stand at a place older than its last turn
    /// ([`Self::stays`]). It takes that turn's place first, so every
    /// place read here says when its tenant last went to a ring's back.
    ///
    /// A ticket that stands in no line moves into none: one lookup. The
    /// order is told of its move all the same ([`Self::met`]): it may come
    /// to stand behind a ticket that stands in a line and waited less.
    pub(super) fn moved(&mut self, from: i32, id: u64, to: i32) {
        self.met = true;
        self.settle();
        let Some(&tenant) = self.tenants.get(&id) else {
            return;
        };
        let Some(&stood) = self.places.get(&(from, tenant)) else {
            return;
        };
        self.leave(from, id);
        self.tenants.insert(id, tenant);
        let place = self.place_in(to, tenant, stood);
        self.stand(to, place, id, tenant);
    }

    /// The place of `tenant` in the ring of `band`, where a ticket of it
    /// comes from a ring in which it held the place `stood`: that place,
    /// or, where it holds one in the ring already, the one of the two
    /// that it keeps ([`Self::of_both`]). Its line of the ring moves to
    /// that place with it. A place is one tenant's in every ring, so no
    /// other tenant's line stands there.
    fn place_in(&mut self, band: i32, tenant: u64, stood: u64) -> u64 {
        match self.places.entry((band, tenant)) {
            hash_map::Entry::Vacant(free) => *free.insert(stood),
            hash_map::Entry::Occupied(mut held) => {
                let at = *held.get();
                let kept = Self::of_both(at, stood);
                if kept != at {
                    held.insert(kept);
                    if let Some(line) = self.lines.remove(&(band, at)) {
                        self.lines.insert((band, kept), line);
                    }
                }
                kept
            }
        }
    }

    /// The place that a tenant of two rings keeps where they meet, of its
    /// places `one` and `other`. A place that a turn sent it to goes over
    /// one that it joined at, and of two such places the later one: its
    /// last turn of either ring puts it behind the tenants that went
    /// longer with none. Of two places that it joined at it keeps the
    /// earlier one: it waits since then with no turn, and a ticket in a
    /// second queue costs it no place. A turn that took its last ticket
    /// of a ring left it no place there, and says nothing here.
    fn of_both(one: u64, other: u64) -> u64 {
        match (one & TURN, other & TURN) {
            (TURN, TURN) => one.max(other),
            (TURN, _) => one,
            (_, TURN) => other,
            _ => one.min(other),
        }
    }

    /// Whether a later document moved a ticket to another queue since the
    /// last call ([`Self::moved`]), one that stands in a line or in none:
    /// the order then holds each ring's lines to its tickets' waits
    /// ([`Order::keep_waiting`]).
    pub(super) fn met(&mut self) -> bool {
        std::mem::take(&mut self.met)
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
        self.sent_back(band, self.joined, line);
        true
    }

    /// Stands `line` in the ring of `band` at the place of `count`, the
    /// count at a turn of the ring that its ticket took ([`TURN`]).
    fn sent_back(&mut self, band: i32, count: u64, line: Line) {
        let place = (count << 1) | TURN;
        if let Some(stands) = self.places.get_mut(&(band, line.tenant)) {
            *stands = place;
        }
        self.lines.insert((band, place), line);
    }

    /// The line at `place` of the ring of `band` took a turn of the ring
    /// as the ring's last line. It stands at the back already and keeps
    /// its place, so its turn moves nothing. The rings keep the count at
    /// that turn, of one line at a time: another line's such turn has
    /// the kept one take its place first ([`Self::settle`]).
    pub(super) fn stays(&mut self, band: i32, place: u64) {
        if self
            .stayed
            .is_some_and(|(of, at, _)| (of, at) != (band, place))
        {
            self.settle();
        }
        self.joined += 1;
        self.stayed = Some((band, place, self.joined));
    }

    /// The line whose last turn left it where it stood ([`Self::stays`])
    /// takes the place of that turn's count, as [`Self::back`] gives one
    /// at a turn. Its ring keeps its order by it: the line was the ring's
    /// last at that turn, and a tenant that went to the ring's back since
    /// counts higher. A line that left that place since moves nowhere.
    fn settle(&mut self) {
        let Some((band, place, count)) = self.stayed.take() else {
            return;
        };
        if let Some(line) = self.lines.remove(&(band, place)) {
            self.sent_back(band, count, line);
        }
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
    /// The band's earliest ticket is asked whether it stands in a line.
    /// While one that stands in none is the band's earliest, the ring
    /// gives no turn, and the band goes by arrival: such a ticket may
    /// have waited less than the one behind it ([`Order::join_line`]),
    /// and the pass asks the earliest ticket alone its age.
    #[inline(always)]
    fn start(order: &Order, _: i32) -> Self {
        let rings = order.tenants.as_deref();
        let lined = |at: &Key| rings.is_some_and(|rings| rings.tenants.contains_key(&at.1));
        Self {
            ahead: [(0, 0); REACH],
            held: 0,
            at: 0,
            after: 0,
            passed: 0,
            more: order.first().is_some_and(lined),
        }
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
    /// where the pass comes to it again with its next ticket. The ring's
    /// last line stands there already and keeps its place: the rings keep
    /// the count at its turn ([`Rings::stays`]). One whose part did not
    /// book keeps its tenant's place, and the pass is past it: the room
    /// its look saw went to another request.
    #[inline(always)]
    fn went(&mut self, order: &mut Order, (Reverse(band), _): Key, booked: bool) {
        if !booked {
            self.passed += 1;
        } else if self.at == self.held && !self.more {
            // The ring's last line stands at its back already: it keeps
            // its place, and the next read starts at it.
            if let Some(rings) = order.tenants.as_deref_mut() {
                rings.stays(band, self.after);
            }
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
