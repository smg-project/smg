use std::{
    cmp::Reverse,
    collections::{btree_set::Range, BTreeSet},
    ops::{Bound, RangeBounds},
    time::{Duration, Instant},
};

use rustc_hash::FxHashMap;

use super::{
    put_back, smallest_first::BySize, tenant_fair::Rings, Asked, Room, SpareHeld, Stands, Ticket,
};
use crate::{
    document::spec::QueueOrder,
    engine::framework::admission::{BandEntries, Part},
};

pub(super) type Key = (Reverse<i32>, u64);

pub(super) type Move = (i32, u64, i32);

pub(super) const REACH: usize = 32;

pub(super) type Asks = (i32, Instant, Duration);

#[derive(Clone, Copy)]
pub(super) struct Starved {
    all: bool,
    /// `None` where the clock holds no time that early: no ticket waited the age.
    by: Option<Instant>,
}

impl Starved {
    #[inline(always)]
    pub(super) fn of((_, now, threshold): Asks) -> Self {
        Self {
            all: threshold.is_zero(),
            by: now.checked_sub(threshold),
        }
    }

    #[inline(always)]
    pub(super) fn at(self, issued: Instant) -> bool {
        self.all || self.by.is_some_and(|by| issued <= by)
    }
}

/// Per ageing queue (`entry.bands.1`), the last aged turn that bypassed a higher band,
/// `limit_percent` or sizing.
#[derive(Debug, Default)]
pub(super) struct AgedPace {
    slots: [Option<(i32, Instant)>; BandEntries::MOST],
    expires: Option<Instant>,
}

impl AgedPace {
    pub(super) fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub(super) fn expired(&self, now: Instant) -> bool {
        self.expires.is_some_and(|until| now >= until)
    }

    pub(super) fn prune(&mut self, entries: Option<&BandEntries>) {
        self.expires = None;
        for slot in &mut self.slots {
            let until = slot.and_then(|(band, at)| {
                let entry = entries?.ageing().find(|e| e.bands.1 == band)?;
                Some(at.checked_add(Duration::from_millis(entry.starvation_threshold_ms.into())))
            });
            match until {
                Some(Some(u)) => self.expires = Some(self.expires.map_or(u, |p| p.max(u))),
                Some(None) => {}
                None => *slot = None,
            }
        }
    }
}

/// The rings stand in step with the arrivals: every way a ticket leaves the arrivals removes it
/// from its line too.
#[derive(Debug, Default)]
#[repr(align(16))]
pub(super) struct Order {
    arrivals: BTreeSet<Key>,
    pub(super) tenants: Option<Box<Rings>>,
    by_size: Option<Box<BySize>>,
    aged: Option<Box<AgedPace>>,
}

const _: () = assert!(size_of::<(std::sync::Arc<str>, Order)>() == 64);

impl Order {
    #[inline(always)]
    fn own(key: &Key, ticket: Option<&Ticket>) -> bool {
        ticket.is_none_or(|ticket| key.0 == Reverse(ticket.band))
    }

    #[inline(always)]
    fn joined(key: &Key, asked: &Asked<'_>) {
        debug_assert!(key.0 .0 >= asked.band, "a queue under its request");
    }

    #[inline(always)]
    fn left(key: &Key, ticket: Option<&Ticket>) {
        debug_assert!(Self::own(key, ticket), "another band's record");
    }

    #[inline(always)]
    pub(super) fn join(&mut self, key: Key, asked: &Asked<'_>) {
        Self::joined(&key, asked);
        self.arrivals.insert(key);
    }

    /// The waiting ticket of `key` joins the line of `tenant` in its
    /// band's ring: the order keeps rings from here. No way into the
    /// order: the ticket stands in the arrivals already, and a ticket
    /// that joins no line goes by its arrival.
    ///
    /// It joins as its band's last ticket alone. A new leader files an
    /// older leader's ticket under its own number, ahead of the tickets
    /// it minted itself, and counts its age from that filing: such a
    /// ticket waited less than the ones behind it. In a line it would
    /// stand as the band's earliest ticket that the ring's pass asks its
    /// age ([`super::File::pass`]), and a tenant would pass an older
    /// ticket behind it. It joins none, and the ring gives no turn while
    /// it is the band's earliest. So every ticket behind a band's
    /// earliest one that stands in a line waited no longer than it.
    ///
    /// Apart from [`Self::join`], which keeps the one call of the
    /// arrivals' insert: with a second call of it here the compiler laid
    /// neither in line, and every ticket's filing paid 27 instructions or
    /// more for that, counted with Callgrind.
    pub(super) fn join_line(&mut self, key: &Key, tenant: u64, spare: &mut Option<Box<Rings>>) {
        debug_assert!(self.arrivals.contains(key), "a ticket that waits no more");
        if (self.arrivals.range(key..).nth(1)).is_some_and(|behind| behind.0 == key.0) {
            return;
        }
        let rings = self
            .tenants
            .get_or_insert_with(|| spare.take().unwrap_or_default());
        rings.file(key.0 .0, key.1, tenant);
        debug_assert!(rings.len() <= self.arrivals.len());
    }

    pub(super) fn gone(&mut self, key: &Key) {
        if let Some(rings) = self.tenants.as_deref_mut() {
            rings.leave(key.0 .0, key.1);
        }
    }

    #[inline(always)]
    pub(super) fn leave(&mut self, key: &Key, ticket: &Ticket) {
        if self.keeps_aside() {
            return self.leave_in_line(key, ticket);
        }
        self.arrivals.remove(key);
        Self::left(key, Some(ticket));
    }

    #[cold]
    #[inline(never)]
    fn leave_in_line(&mut self, key: &Key, ticket: &Ticket) {
        if let Some(by_size) = self.by_size.as_deref_mut() {
            by_size.taken_out(key.0, key.1, Some(ticket));
        }
        self.arrivals.remove(key);
        Self::left(key, Some(ticket));
        self.gone(key);
    }

    #[inline(always)]
    pub(super) fn leave_first(&mut self, ticket: Option<&Ticket>) {
        if self.keeps_aside() {
            return self.leave_first_aside(ticket);
        }
        self.leave_first_unsized(ticket);
    }

    #[inline(always)]
    pub(super) fn leave_first_unsized(&mut self, ticket: Option<&Ticket>) {
        debug_assert!(
            !self.keeps_aside(),
            "the order keeps rings or tickets by size"
        );
        let first = self.arrivals.pop_first();
        debug_assert!(
            first.is_none_or(|key| Self::own(&key, ticket)),
            "another band's record"
        );
    }

    #[cold]
    #[inline(never)]
    fn leave_first_aside(&mut self, ticket: Option<&Ticket>) {
        let Some(&key) = self.arrivals.first() else {
            return;
        };
        if let Some(by_size) = self.by_size.as_deref_mut() {
            by_size.taken_out(key.0, key.1, ticket);
        }
        self.arrivals.pop_first();
        Self::left(&key, ticket);
        self.gone(&key);
    }

    pub(super) fn keep_waiting(&mut self, tickets: &FxHashMap<u64, Ticket>) -> usize {
        let before = self.arrivals.len();
        let mut by_size = self.by_size.as_deref_mut();
        let has_rings = self.tenants.is_some();
        let mut gone = Vec::new();
        self.arrivals.retain(|key| {
            let ticket = tickets.get(&key.1);
            let waits = ticket.is_some_and(|ticket| ticket.stands == Stands::Waiting);
            if !waits {
                Self::left(key, ticket);
                if let Some(by_size) = by_size.as_deref_mut() {
                    by_size.taken_out(key.0, key.1, ticket);
                }
                if has_rings {
                    gone.push((key.0 .0, key.1));
                }
            }
            waits
        });
        self.by_size.take_if(|by_size| by_size.is_empty());
        if !gone.is_empty() {
            if let Some(rings) = self.tenants.as_deref_mut() {
                rings.leave_all(&gone);
            }
        }
        self.tenants.take_if(|rings| rings.is_empty());
        before - self.arrivals.len()
    }

    fn lined_by_wait(&mut self, tickets: &FxHashMap<u64, Ticket>) {
        let Some(rings) = self.tenants.as_deref_mut() else {
            return;
        };
        let mut behind: Option<(Reverse<i32>, Instant)> = None;
        for key in self.arrivals.iter().rev() {
            let Some(ticket) = tickets.get(&key.1) else {
                continue;
            };
            let earliest = behind.filter(|(band, _)| *band == key.0).map(|(_, at)| at);
            if earliest.is_some_and(|at| at < ticket.ordered) {
                rings.leave(key.0 .0, key.1);
            }
            let at = earliest.map_or(ticket.ordered, |at| at.min(ticket.ordered));
            behind = Some((key.0, at));
        }
    }

    pub(super) fn refiled(&mut self, moves: Vec<Move>, tickets: &FxHashMap<u64, Ticket>) {
        for &(from, id, to) in &moves {
            let key = (Reverse(from), id);
            let stood = self.arrivals.remove(&key);
            debug_assert!(stood, "a waiting ticket stands in its order");
            // Its record names the band it joins.
            Self::left(&key, None);
            if let Some(by_size) = self.by_size.as_deref_mut() {
                by_size.taken_out(key.0, id, tickets.get(&id));
            }
            self.arrivals.insert((Reverse(to), id));
        }
        self.by_size.take_if(|by_size| by_size.is_empty());
        if let Some(rings) = self.tenants.as_deref_mut() {
            rings.moved(moves);
            self.lined_by_wait(tickets);
            self.tenants.take_if(|rings| rings.is_empty());
        }
    }

    /// Under the hold of the file's lock that joined it, so it waits here.
    pub(super) fn sized(&mut self, key: Key, part: Part, spare: &mut Option<Box<BySize>>) {
        debug_assert!(self.arrivals.contains(&key), "it joined under this hold");
        let by_size = self
            .by_size
            .get_or_insert_with(|| spare.take().unwrap_or_default());
        by_size.joins(key.0 .0, part, key.1);
    }

    pub(super) fn from_arrivals(arrivals: BTreeSet<Key>) -> Self {
        debug_assert!(arrivals.is_empty());
        Self {
            arrivals,
            tenants: None,
            by_size: None,
            aged: None,
        }
    }

    pub(super) fn can_age(&self, band: i32, starved: Starved) -> bool {
        self.aged.as_deref().is_none_or(|pace| {
            pace.slots
                .iter()
                .flatten()
                .find(|&&(b, _)| b == band)
                .is_none_or(|&(_, at)| starved.at(at))
        })
    }

    pub(super) fn record_aged(&mut self, band: i32, now: Instant, threshold: Duration) {
        let pace = self.aged.get_or_insert_default();
        if let Some(slot) = pace.slots.iter_mut().min_by_key(|s| match s {
            Some((b, _)) if *b == band => (0, None),
            None => (1, None),
            Some((_, at)) => (2, Some(*at)),
        }) {
            *slot = Some((band, now));
        }
        if let Some(until) = now.checked_add(threshold) {
            pace.expires = Some(pace.expires.map_or(until, |prev| prev.max(until)));
        }
    }

    pub(super) fn prune_aged(&mut self, entries: Option<&BandEntries>) {
        if let Some(pace) = self.aged.as_deref_mut() {
            pace.prune(entries);
            self.aged.take_if(|p| p.is_empty());
        }
    }

    pub(super) fn restore_aged(&mut self, pace: Box<AgedPace>) {
        self.aged = Some(pace);
    }

    pub(super) fn take_aged(&mut self) -> Option<Box<AgedPace>> {
        self.aged.take()
    }

    pub(super) fn ticket_aged(
        &self,
        (band, issued): (i32, Instant),
        entries: &BandEntries,
        now: Instant,
    ) -> bool {
        entries
            .ageing()
            .find(|entry| entry.names(band))
            .is_some_and(|entry| {
                let threshold = Duration::from_millis(entry.starvation_threshold_ms.into());
                let starved = Starved::of((band, now, threshold));
                starved.at(issued) && self.can_age(entry.bands.1, starved)
            })
    }

    pub(super) fn take_empty(
        &mut self,
    ) -> (BTreeSet<Key>, Option<Box<Rings>>, Option<Box<BySize>>) {
        debug_assert!(self.arrivals.is_empty());
        self.aged = None;
        (
            std::mem::take(&mut self.arrivals),
            self.tenants.take(),
            self.by_size.take(),
        )
    }

    pub(super) fn behind_of(&self, key: &Key) -> Option<&Key> {
        let behind = (Bound::Excluded(*key), Bound::Included((key.0, u64::MAX)));
        self.arrivals.range(behind).next()
    }

    pub(super) fn any_behind(&self, key: &Key) -> bool {
        self.behind_of(key).is_some()
    }

    pub(super) fn rejoin(
        &mut self,
        key: Key,
        ticket: &Ticket,
        (tenant, by): (u64, QueueOrder),
        tickets: &FxHashMap<u64, Ticket>,
        spare: &mut SpareHeld,
    ) {
        if self.keeps_aside() {
            for &(band, id) in self.arrivals.range((key.0, u64::MIN)..key).rev() {
                let Some(ahead) = tickets.get(&id).filter(|t| t.ordered > ticket.ordered) else {
                    break;
                };
                if let Some(r) = self.tenants.as_deref_mut() {
                    r.leave(band.0, id);
                }
                if let Some(s) = self.by_size.as_deref_mut() {
                    s.taken_out(band, id, Some(ahead));
                }
            }
            self.tenants.take_if(|r| r.is_empty());
            self.by_size.take_if(|s| s.is_empty());
        }
        if put_back(key.1) {
            return;
        }
        let next = self.behind_of(&key).copied();
        let older = |id| tickets.get(&id).filter(|t| t.ordered >= ticket.ordered);
        match by {
            QueueOrder::TenantFair
                if next.is_none_or(|b| older(b.1).is_some() && self.in_line(&b)) =>
            {
                let rings = self
                    .tenants
                    .get_or_insert_with(|| spare.rings.take().unwrap_or_default());
                rings.file(key.0 .0, key.1, tenant);
                debug_assert!(rings.len() <= self.arrivals.len());
            }
            QueueOrder::SmallestFirst
                if next.is_none_or(|b| {
                    older(b.1)
                        .zip(self.by_size.as_deref())
                        .is_some_and(|(t, s)| s.holds(b.0, t.part, b.1))
                }) =>
            {
                self.sized(key, ticket.part, &mut spare.by_size);
            }
            _ => {}
        }
    }

    /// The ticket of its band that stands just ahead of the ticket of
    /// `key`: one search.
    pub(super) fn ahead_of(&self, key: &Key) -> Option<&Key> {
        self.arrivals.range((key.0, u64::MIN)..*key).next_back()
    }

    #[inline(always)]
    pub(super) fn in_line(&self, key: &Key) -> bool {
        let rings = self.tenants.as_deref();
        rings.is_some_and(|r| r.lined(key.1))
    }

    pub(super) fn lined_ahead(&self, key: &Key) -> Option<u64> {
        self.tenants.as_deref()?.ahead_of(key.0 .0, key.1)
    }

    pub(super) fn sized_again(
        &mut self,
        by_size: impl Fn(i32) -> bool,
        record: impl Fn(u64) -> Option<(Part, Instant)>,
    ) {
        let waiting = self.arrivals.iter().rev();
        let waiting = waiting.map(|&(Reverse(band), id)| (band, id));
        let sized = self.by_size.get_or_insert_default();
        sized.filed_again(waiting, by_size, record);
        self.by_size.take_if(|sized| sized.is_empty());
    }

    #[inline(always)]
    pub(super) fn keeps_aside(&self) -> bool {
        self.tenants.is_some() | self.by_size.is_some()
    }

    #[inline(always)]
    pub(super) fn keeps_by_size(&self) -> bool {
        self.by_size.is_some()
    }

    #[inline(always)]
    pub(super) fn by_size(&self) -> Option<&BySize> {
        self.by_size.as_deref()
    }

    #[inline(always)]
    pub(super) fn by_size_mut(&mut self) -> Option<&mut BySize> {
        self.by_size.as_deref_mut()
    }

    pub(super) fn first_by_size(&self, tickets: &FxHashMap<u64, Ticket>) -> bool {
        let Some(by_size) = self.by_size.as_deref() else {
            return false;
        };
        let all = self.arrivals.len() == by_size.len();
        all || self.arrivals.first().is_some_and(|&(band, id)| {
            let ticket = tickets.get(&id);
            ticket.is_some_and(|ticket| by_size.holds(band, ticket.part, id))
        })
    }

    #[inline(always)]
    pub(super) fn first(&self) -> Option<&Key> {
        self.arrivals.first()
    }

    #[inline(always)]
    pub(super) fn first_behind(&self, band: i32, behind: Option<&Key>) -> Option<&Key> {
        let first = self.arrivals.first().filter(|at| at.0 == Reverse(band));
        first.filter(|at| behind.is_none_or(|went| *at > went))
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.arrivals.is_empty()
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        self.arrivals.len()
    }

    #[inline(always)]
    pub(super) fn range(&self, run: impl RangeBounds<Key>) -> Range<'_, Key> {
        self.arrivals.range(run)
    }
}

pub(super) enum Look<'t> {
    Take(Key, &'t mut Ticket),
    Past,
    Gone(Key),
    End,
}

pub(super) trait Chooses: Sized {
    const EVERY_TURN: bool;

    /// It is read ahead of the pass's turns: a turn takes its key out of the order.
    fn start(order: &Order, band: i32) -> Self;

    #[inline(always)]
    fn held_back(_: &Order, _: &FxHashMap<u64, Ticket>, _: i32, _: Option<&Key>) -> bool {
        false
    }

    /// Each look must consume at least one ticket of the order's reach: the pass asks again behind
    /// every answer but [`Look::End`], with no bound of its own, under the file's lock.
    fn next<'t>(
        &mut self,
        order: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        asks: Asks,
    ) -> Look<'t>;

    fn went(&mut self, _order: &mut Order, _key: Key, _booked: bool) {}
}
