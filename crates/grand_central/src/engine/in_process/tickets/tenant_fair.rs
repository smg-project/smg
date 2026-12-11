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
//! a pass meets it at the line's front and drops it, or until its tenant
//! files again and finds it there ([`Rings::file`]). The rings hold fewer
//! than twice the tickets that wait: past that, a filing has them drop
//! every ticket that waits no more ([`Order::join_line`]).

use std::{
    cmp::Reverse,
    collections::{btree_map, hash_map, BTreeMap, VecDeque},
    ops::Bound,
};

use rustc_hash::{FxHashMap, FxHashSet};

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
    /// The count at which its tenant came to wait in the ring: a new
    /// line's place. A place over it is a turn's ([`Rings::back`]). Where
    /// two rings meet, a tenant of both waits since the earlier of its
    /// two counts ([`Rings::meets`]).
    since: u64,
    /// Its earliest ticket: the one a pass looks at.
    first: u64,
    /// The tickets behind it, the earliest first. A tenant that waits with
    /// one ticket allocates nothing.
    rest: VecDeque<u64>,
}

impl Line {
    /// The line of `tenant` that waits since the count `since`, with the
    /// one ticket `first`.
    const fn of(tenant: u64, since: u64, first: u64) -> Self {
        Self {
            tenant,
            since,
            first,
            rest: VecDeque::new(),
        }
    }

    /// Files ticket `id` where its number stands. A new ticket's number is
    /// the highest, so it goes to the back. A number that an older leader
    /// minted stands ahead of this leader's own, as in the band's order.
    // In line at the filing of a ticket whose tenant waits: the rings'
    // own filing calls it from two places, and out of line it ran 40
    // instructions a filing, counted with Callgrind.
    #[inline(always)]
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
    /// tenant last went to the ring's back, and a band's lowest place
    /// takes its next turn.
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
    /// its place and the count at that turn ([`Self::back`]). The line
    /// takes the place of that count before a place is read beside
    /// another ring's ([`Self::settle`]).
    stayed: Option<(i32, u64, u64)>,
    /// The band, the place and the tenant of the line that its last
    /// ticket left most lately: no line stands there for a turn to keep
    /// ([`Self::back`]).
    emptied: Option<(i32, u64, u64)>,
    /// A tenant's last turn of a ring that no line of the ring says any
    /// more, by band and tenant: the count at it. A turn that took the
    /// tenant's last ticket there is kept ([`Self::keep_turn`]), and so
    /// is the turn of a line that its last ticket left since, as where
    /// its host gave the ticket up ([`Self::keep_place`]). The tenant may
    /// wait in another ring that a later document joins with it
    /// ([`Self::met`]). Rings of one band keep none.
    left: FxHashMap<(i32, u64), u64>,
    /// How many such turns the rings keep before they drop those of the
    /// tenants that wait in no ring: twice what the last drop left, and
    /// one for each place and each moving ticket that it read
    /// ([`Self::kept`]).
    most: usize,
    /// The band of the rings' first line.
    only: Option<i32>,
    /// Whether a line stood in a second band since: a tenant may wait in
    /// two rings from there on.
    spread: bool,
    /// Whether a later document moved a ticket to another queue since the
    /// order last asked ([`Self::met`]): one that stands in a line, or one
    /// that stands in none.
    met: bool,
    /// The queues between which such a document moved a ticket that
    /// stood in a line: the one it left and the one it came to.
    between: Vec<(i32, i32)>,
    /// The tickets that such a document took out of their lines, each
    /// with the queue it moves to, its number, its tenant, and the place
    /// and the count of the line it left ([`Self::moved`]). Every one of
    /// them leaves its ring before the first one stands in another
    /// ([`Self::met`]): a ring whose tickets move on while another
    /// ring's arrive meets none of those.
    moving: Vec<(i32, u64, u64, u64, u64)>,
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
    /// tenant that held no ticket of the band joins the ring's back, in a
    /// line of its own: its new count is no line's place yet.
    ///
    /// `waits` says whether a ticket of the band waits still. The front
    /// ticket of the tenant's line may wait no more: its turn came by
    /// arrival, which tells the rings nothing. The line then drops such
    /// tickets first ([`Self::file_behind_gone`]). A tenant with none left
    /// joins the ring's back, as one that left the ring does: it keeps
    /// no place by a ticket that had its turn.
    pub(super) fn file(&mut self, band: i32, id: u64, tenant: u64, waits: impl Fn(u64) -> bool) {
        let hash_map::Entry::Vacant(unfiled) = self.tenants.entry(id) else {
            return;
        };
        unfiled.insert(tenant);
        match self.places.entry((band, tenant)) {
            hash_map::Entry::Vacant(free) => {
                self.joined += 1;
                let place = *free.insert(self.joined);
                self.lines
                    .insert((band, place), Line::of(tenant, place, id));
                self.lined(band);
            }
            hash_map::Entry::Occupied(held) => {
                let line = self.lines.get_mut(&(band, *held.get()));
                if let Some(line) = line.filter(|line| waits(line.first)) {
                    return line.file(id);
                }
                self.file_behind_gone(band, id, tenant, &waits);
            }
        }
    }

    /// [`Self::file`] where the front ticket of the tenant's line waits no
    /// more: the line drops such tickets ([`Self::drop_gone`]), and the
    /// ticket stands in what is left of it, or in a new line at the ring's
    /// back.
    ///
    /// Out of line: a filing comes here only where the front ticket of
    /// its tenant's line had its turn by arrival. In line, these rows
    /// gave the rings' two filings a shared callee, and each filing ran
    /// it out of line.
    #[cold]
    #[inline(never)]
    fn file_behind_gone(&mut self, band: i32, id: u64, tenant: u64, waits: &dyn Fn(u64) -> bool) {
        self.drop_gone(band, tenant, waits);
        let place = *self.places.entry((band, tenant)).or_insert_with(|| {
            self.joined += 1;
            self.joined
        });
        self.stand(band, place, id, tenant, place);
    }

    /// A line stands in the ring of `band`: the rings keep whether lines
    /// stood in two bands since their first ([`Self::spread`]).
    fn lined(&mut self, band: i32) {
        match self.only {
            None => self.only = Some(band),
            Some(only) => self.spread |= only != band,
        }
    }

    /// The line of `tenant` in the ring of `band` drops its front tickets
    /// that wait no more, as `waits` says: each leaves it as a ticket
    /// that leaves the order does ([`Self::leave`]). A line with no
    /// ticket left goes, and its tenant leaves the ring.
    fn drop_gone(&mut self, band: i32, tenant: u64, waits: &dyn Fn(u64) -> bool) {
        // Each round takes the line's front ticket out, so no front
        // ticket is met twice.
        let mut dropped = None;
        loop {
            let place = self.places.get(&(band, tenant));
            let line = place.and_then(|place| self.lines.get(&(band, *place)));
            match line.map(|line| line.first) {
                Some(first) if dropped != Some(first) && !waits(first) => {
                    self.leave(band, first);
                    dropped = Some(first);
                }
                _ => return,
            }
        }
    }

    /// Ticket `id` of `tenant` stands in the line at `place` of the ring
    /// of `band`: its tenant's line there, or a new one, whose tenant
    /// waits in that ring since the count `since`.
    fn stand(&mut self, band: i32, place: u64, id: u64, tenant: u64, since: u64) {
        match self.lines.entry((band, place)) {
            btree_map::Entry::Occupied(line) => line.into_mut().file(id),
            btree_map::Entry::Vacant(free) => {
                free.insert(Line::of(tenant, since, id));
                self.lined(band);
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
    ///
    /// A line that goes with its last ticket takes no turn off its
    /// tenant's record: rings that held lines of a second band keep the
    /// turn that sent it to its place ([`Self::keep_place`]).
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
            let since = line.remove().since;
            let at = place.remove();
            self.emptied = Some((band, at, tenant));
            if self.spread {
                self.keep_place(band, at, tenant, since);
            }
        }
    }

    /// The line of `tenant` at `place` of the ring of `band` went with
    /// its last ticket, and its tenant waited there since the count
    /// `since`. Where a turn of the ring sent the line to that place, the
    /// rings keep the count at that turn, as they keep a turn that took a
    /// tenant's last ticket ([`Self::keep_turn`]): the tenant may wait in
    /// another ring, and a ticket that its host gave up, or one that
    /// waited its longest, undoes no turn. A place over the line's own
    /// count is a turn's, and so is the turn that a ring's last line took
    /// where it stood ([`Self::stayed`]).
    ///
    /// Out of line: only rings that held lines of two bands come here.
    #[cold]
    #[inline(never)]
    fn keep_place(&mut self, band: i32, place: u64, tenant: u64, since: u64) {
        let stayed = self.stayed.filter(|&(of, at, _)| (of, at) == (band, place));
        let turn = stayed.map(|(.., count)| count);
        if let Some(count) = turn.or_else(|| (place > since).then_some(place)) {
            self.kept(band, tenant, count);
        }
    }

    /// Ticket `id` leaves the ring of `from` for the ring of `to`: a
    /// later document gives its request's number another queue
    /// ([`Order::refiled`]). It leaves its tenant's line here, and its
    /// tenant keeps its place in that ring with a ticket left there. It
    /// stands in the ring of `to` once every ticket that the document
    /// moves has left its ring ([`Self::met`]): two rings whose tickets
    /// only pass through one queue, one's out of it and the other's into
    /// it, do not meet there.
    ///
    /// A ring's last line may stand at a place older than its last turn
    /// ([`Self::back`]). It takes that turn's place first, so the place
    /// read here says when its tenant last went to a ring's back.
    ///
    /// A ticket that stands in no line moves into none: one lookup. The
    /// order is told of its move all the same ([`Self::met`]): it may come
    /// to stand behind a ticket that stands in a line and waited less.
    ///
    /// The ticket is noted as moving ahead of its leave: its tenant may
    /// hold no place until it stands again, and waits all the same where
    /// that leave drops kept turns ([`Self::kept`]).
    pub(super) fn moved(&mut self, from: i32, id: u64, to: i32) {
        self.met = true;
        self.settle();
        let Some(&tenant) = self.tenants.get(&id) else {
            return;
        };
        let Some(&stood) = self.places.get(&(from, tenant)) else {
            return;
        };
        let Some(since) = self.lines.get(&(from, stood)).map(|line| line.since) else {
            return;
        };
        self.moving.push((to, id, tenant, stood, since));
        self.leave(from, id);
        self.tenants.insert(id, tenant);
        if !self.between.contains(&(from, to)) {
            self.between.push((from, to));
        }
    }

    /// The place of `tenant` in the ring of `band` and the count since
    /// which it waits there, where a ticket of it comes from a ring in
    /// which its line stood at `stood` and waited since `since`. A tenant
    /// that holds no ticket of the ring joins it with both, and not at
    /// the back: a place is the count at which its tenant last went to a
    /// ring's back, and one count serves every ring. So the tenants of a
    /// ring keep the order of their turns in the ring they move to.
    ///
    /// A tenant of both rings waits since the earlier of its two counts,
    /// and stands at the later of that count and its last turn of either
    /// ring: a place over its line's own count is a turn's
    /// ([`Self::back`]). Its line of the ring moves to that place with
    /// it. A place is one tenant's in every ring, so no other tenant's
    /// line stands there.
    ///
    /// So a turn in one ring is not undone by an older place in the
    /// other: the tenant stands behind every tenant that went to a back
    /// ahead of that turn. And a tenant that took no turn keeps the
    /// earlier of its places: a ticket that it files in a second ring
    /// costs it no turn that the first ring owed it.
    fn meets(&mut self, band: i32, tenant: u64, stood: u64, since: u64) -> (u64, u64) {
        let mut held = match self.places.entry((band, tenant)) {
            hash_map::Entry::Vacant(free) => {
                free.insert(stood);
                return (stood, since);
            }
            hash_map::Entry::Occupied(held) => held,
        };
        let at = *held.get();
        let Some(mut line) = self.lines.remove(&(band, at)) else {
            held.insert(stood);
            return (stood, since);
        };
        let turn = |place: u64, since: u64| if place > since { place } else { 0 };
        let turned = turn(at, line.since).max(turn(stood, since));
        line.since = line.since.min(since);
        let (place, since) = (line.since.max(turned), line.since);
        held.insert(place);
        self.lines.insert((band, place), line);
        (place, since)
    }

    /// Whether a later document moved a ticket to another queue since the
    /// last call ([`Self::moved`]), one that stands in a line or in none:
    /// the order then holds each ring's lines to its tickets' waits
    /// ([`Order::keep_waiting`]).
    ///
    /// The tickets that left their lines stand in the rings they moved
    /// to from here: each in its tenant's line there, where its number
    /// stands ([`Self::meets`]). Every one of them left its ring ahead
    /// of that, so a line meets the lines of the ring it comes to alone.
    ///
    /// A turn that the rings keep of a tenant counts where its ring meets
    /// another ([`Self::left`]). It goes with its queue: to the queue
    /// that the document in force gives its queue's own priority, as
    /// `queue_of` says, and to each queue that a ticket of its ring moved
    /// to. So the turn of a ring that holds no ticket any more is kept
    /// too, and the queue that the rings meet in decides nothing: its
    /// own priority or a new one, and one that no queue holds any more
    /// goes. The tenant's line of such a queue then stands behind that
    /// turn ([`Self::behind`]), and behind a turn of its line in a ring
    /// whose tickets moved to it. The kept turns move all at once.
    pub(super) fn met(&mut self, queue_of: &dyn Fn(i32) -> Option<i32>) -> bool {
        let between = std::mem::take(&mut self.between);
        if !self.left.is_empty() {
            let mut carried = FxHashMap::default();
            for (&(of, tenant), &count) in &self.left {
                let moved = between.iter().filter(|(from, _)| *from == of);
                let moved = moved.map(|&(_, to)| to);
                for to in queue_of(of).into_iter().chain(moved) {
                    let last = carried.entry((to, tenant)).or_insert(count);
                    *last = (*last).max(count);
                }
            }
            self.left = carried;
        }
        let mut turns = Vec::new();
        for &(from, to) in &between {
            let lines = self.lines.range((from, 0)..=(from, u64::MAX));
            let turned = lines.filter(|(&(_, place), line)| place > line.since);
            turns.extend(turned.map(|(&(_, place), line)| (to, line.tenant, place)));
        }
        for (to, id, tenant, stood, since) in std::mem::take(&mut self.moving) {
            let (place, since) = self.meets(to, tenant, stood, since);
            self.stand(to, place, id, tenant, since);
        }
        // A place may stand again where a line emptied: the note of that
        // line goes.
        self.emptied = None;
        if !self.left.is_empty() {
            // A last line that took a turn where it stood takes that
            // turn's place first: a kept turn sends it on from there.
            self.settle();
            turns.extend(self.left.iter().map(|(of, count)| (of.0, of.1, *count)));
        }
        for (band, tenant, count) in turns {
            self.behind(band, tenant, count);
        }
        std::mem::take(&mut self.met)
    }

    /// The line of `tenant` in the ring of `band` stands at `count`, the
    /// count at a turn of its tenant, where it stood ahead of that. No
    /// other line stands there: the count is that one turn's.
    fn behind(&mut self, band: i32, tenant: u64, count: u64) {
        let Some(at) = self.places.get_mut(&(band, tenant)) else {
            return;
        };
        if *at >= count {
            return;
        }
        if let Some(line) = self.lines.remove(&(band, *at)) {
            *at = count;
            self.lines.insert((band, count), line);
        }
    }

    /// A ticket of the line at `place` of the ring of `band` took a turn
    /// by the ring: the line goes to the ring's back. Answers whether the
    /// pass may find a line behind that place. A tenant that left the
    /// ring with that ticket stands nowhere, and joins the back with its
    /// next one.
    ///
    /// The ring's `last` line stands at the back already. It keeps its
    /// place, so its turn moves nothing, and the rings keep the count at
    /// that turn, of one line at a time: another line's such turn has the
    /// kept one take its place first ([`Self::settle`]). A line that the
    /// turn's ticket left empty stands nowhere, and no place keeps its
    /// turn ([`Self::took_last`]).
    ///
    /// Out of line, and the one call of a turn: in line, the rows of a
    /// last line's turn stood in the frame that every order's pass
    /// shares.
    #[inline(never)]
    pub(super) fn back(&mut self, band: i32, place: u64, last: bool) -> bool {
        if last {
            if !self.took_last(band, place) {
                let kept = self.stayed.map(|(of, at, _)| (of, at));
                if kept.is_some_and(|kept| kept != (band, place)) {
                    self.settle();
                }
                self.joined += 1;
                self.stayed = Some((band, place, self.joined));
            }
            return true;
        }
        let Some(line) = self.lines.remove(&(band, place)) else {
            self.took_last(band, place);
            return false;
        };
        self.joined += 1;
        self.sent_back(band, self.joined, line);
        true
    }

    /// Whether the turn's ticket left the line at `place` of the ring of
    /// `band` empty ([`Self::leave`]): its tenant left that ring by the
    /// turn. Rings that held lines of a second band keep the turn
    /// ([`Self::keep_turn`]): the tenant may wait in another ring. Rings
    /// of one band test that and keep nothing.
    fn took_last(&mut self, band: i32, place: u64) -> bool {
        let Some((of, at, tenant)) = self.emptied else {
            return false;
        };
        if (of, at) != (band, place) {
            return false;
        }
        if self.spread {
            self.keep_turn(band, tenant);
        }
        true
    }

    /// Keeps the turn of the ring of `band` that took the last ticket of
    /// `tenant` there, by its count. The tenant holds no line of that
    /// ring to say so. Where that ring meets another in which the tenant
    /// waits, the tenant stands behind that turn ([`Self::met`]): so no
    /// tenant gains a turn by the ring that it left.
    ///
    /// Out of line: only rings that held lines of two bands come here.
    #[cold]
    #[inline(never)]
    fn keep_turn(&mut self, band: i32, tenant: u64) {
        self.joined += 1;
        self.kept(band, tenant, self.joined);
    }

    /// Keeps `count`, the count at a turn of `tenant` in the ring of
    /// `band`, as the tenant's last turn there: a later count that the
    /// rings keep of the two stands.
    ///
    /// Past [`Self::most`] kept turns the rings drop those of every
    /// tenant that waits in no ring: its next ticket joins a ring's back,
    /// behind any turn it took. A tenant waits where it holds a place, and
    /// where a later document moves a ticket of it ([`Self::moving`]). A
    /// drop reads every such place and ticket, and gives back the room of
    /// the places that tenants left: a walk of a table reads its room. So
    /// the next drop waits for as many kept turns again as this one read
    /// of them, beside twice what it left: however many tenants wait, a
    /// kept turn pays for a fixed part of one drop.
    fn kept(&mut self, band: i32, tenant: u64, count: u64) {
        let last = self.left.entry((band, tenant)).or_insert(count);
        *last = (*last).max(count);
        if self.left.len() > self.most {
            let lined = self.places.keys().map(|of| of.1);
            let moving = self.moving.iter().map(|moves| moves.2);
            let waits: FxHashSet<u64> = lined.chain(moving).collect();
            self.left.retain(|of, _| waits.contains(&of.1));
            self.left.shrink_to_fit();
            self.places.shrink_to_fit();
            self.most = 2 * self.left.len() + self.places.len() + self.moving.len();
        }
    }

    /// Stands `line` in the ring of `band` at `place`, the count at a turn
    /// of the ring that a ticket of it took.
    fn sent_back(&mut self, band: i32, place: u64, line: Line) {
        if let Some(stands) = self.places.get_mut(&(band, line.tenant)) {
            *stands = place;
        }
        self.lines.insert((band, place), line);
    }

    /// The line whose last turn left it where it stood ([`Self::back`])
    /// takes the place of that turn's count, as a turn gives any other
    /// line one. Its ring keeps its order by it: the line was the ring's
    /// last at that turn, and a tenant that went to the ring's back since
    /// counts higher. A line that left that place since moves nowhere.
    ///
    /// Out of line: a turn calls it only where another line's turn stands
    /// kept, and a pushed document once a ticket that it moves.
    #[cold]
    #[inline(never)]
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
    /// last line stands there already and keeps its place, and the next
    /// read starts at it: the rings keep the count at its turn
    /// ([`Rings::back`]). One whose part did not book keeps its tenant's
    /// place, and the pass is past it: the room its look saw went to
    /// another request.
    #[inline(always)]
    fn went(&mut self, order: &mut Order, (Reverse(band), _): Key, booked: bool) {
        if !booked {
            self.passed += 1;
        } else if let Some(rings) = order.tenants.as_deref_mut() {
            let last = self.at == self.held && !self.more;
            self.more |= rings.back(band, self.after, last);
            if last {
                self.after = self.after.saturating_sub(1);
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/in_process/tickets/tenant_fair/tests.rs"]
mod tests;
