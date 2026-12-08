//! One model's waiting tickets in their order, and what the order of a
//! band (its queue's `order`) answers the band's pass.
//!
//! [`Order`] keeps the tickets by band and arrival: every order's one
//! truth of the bands, the cap and the count. A band whose entry says an
//! order other than `fifo` has a pass ([`super::File::pass`]). The pass
//! asks the band's order for the band's next ticket ([`Chooses::next`]),
//! books its part, and gives it its turn where the part books. One type
//! an order answers, each in a file of its own.

use std::{
    cmp::Reverse,
    collections::{btree_set::Range, BTreeSet},
    ops::RangeBounds,
    time::{Duration, Instant},
};

use rustc_hash::FxHashMap;

use super::{tenant_fair::Rings, Asked, Room, Stands, Ticket};

/// A waiting ticket's place in its model's order: its band, the higher
/// first, then its number.
pub(super) type Key = (Reverse<i32>, u64);

/// The most tickets of one band that one pass reads: an order's reach.
pub(super) const REACH: usize = 32;

/// What a pass asks its order with: the band, the pass's one instant, and
/// the age at which a ticket of the band's entry is starved.
pub(super) type Asks = (i32, Instant, Duration);

/// Which tickets are starved at a pass's instant: those issued at that
/// instant less their entry's threshold, or earlier. An order that asks
/// each ticket of its reach its age takes this once a pass, and compares
/// two times a ticket: the clock's own subtraction is a call a ticket.
#[derive(Clone, Copy)]
pub(super) struct Starved {
    /// Whether the threshold is no time at all: every ticket is starved.
    all: bool,
    /// The latest issue time of a starved ticket. `None` where the clock
    /// holds no time that early: no ticket is starved.
    by: Option<Instant>,
}

impl Starved {
    /// By a pass's asks: its instant less the threshold.
    #[inline(always)]
    pub(super) fn of((_, now, threshold): Asks) -> Self {
        Self {
            all: threshold.is_zero(),
            by: now.checked_sub(threshold),
        }
    }

    /// Whether a ticket issued at `issued` is starved: whether it waited
    /// the threshold or longer, as the clock's own subtraction answers
    /// (`now.saturating_duration_since(issued) >= threshold`).
    #[inline(always)]
    pub(super) fn at(self, issued: Instant) -> bool {
        self.all || self.by.is_some_and(|by| issued <= by)
    }
}

/// One model's waiting tickets of one admission: the higher band first,
/// then the lower number.
///
/// A ticket joins at its filing ([`Self::join`]). It leaves at its turn,
/// or where it leaves the file ([`Self::leave`], [`Self::leave_first`]).
/// A pushed document and the file's close take out every ticket that
/// waits no more ([`Self::keep_waiting`]). There is no other way in or
/// out. Each one is handed the request or the ticket's record. All but
/// [`Self::leave_first`] come through [`Self::joined`] or [`Self::left`]:
/// an order that keeps data of its own beside the arrivals turns it in
/// those two. Data that must stand in step with the arrivals turns in
/// [`Self::leave_first`] too: the rings below need not.
///
/// The order keeps the rings of `tenant-fair` beside the arrivals, from
/// the first ticket that joins a line until a pushed document finds no
/// waiting ticket in them. A ticket filed under an entry that says
/// `tenant-fair` joins its tenant's line under its filing's own hold of
/// the lock, out of line ([`Self::join_line`]): the filing of a ticket of
/// any other order runs no row of the rings. A ticket that leaves by its
/// key pays one test for them: whether its order keeps rings. Behind that
/// test it leaves out of line, and its tenant's line with it
/// ([`Self::leave_in_line`]).
///
/// The order's first ticket leaves with no word to the rings
/// ([`Self::leave_first`]): a turn of any other order pays nothing for
/// them. So a line may keep, at its front, a ticket whose turn came by
/// arrival, as the order's first ticket. The rings are no truth of who waits:
/// the arrivals and the records are. A pass that meets such a ticket at
/// the front of its line drops it there ([`Self::gone`]). And the rings
/// hold fewer than twice the tickets that wait: a ticket that would join
/// a line past that has them drop every ticket that waits no more first,
/// and a pushed document has them drop those too ([`Self::keep_lined`]).
///
/// The record is laid on 32 bytes. The rings' pointer grew it from 24
/// bytes to 32, and an entry of an admission's map of orders from 40 to
/// 48: each lookup of an order then found its entry by two instructions
/// in place of one, in the ask and wherever a ticket leaves, counted
/// with Callgrind. An entry of 64 bytes is found by one shift.
#[derive(Debug, Default)]
#[repr(align(32))]
pub(super) struct Order {
    /// The tickets by band and arrival.
    arrivals: BTreeSet<Key>,
    /// The rings of the bands whose entry says `tenant-fair`: those
    /// bands' tickets by tenant, beside their arrival. None until a
    /// ticket joins a line. Behind one pointer: laid in the record, the
    /// rings grew it fivefold, and each lookup of a model's order paid
    /// three instructions for that, counted with Callgrind.
    pub(super) tenants: Option<Box<Rings>>,
}

impl Order {
    /// Whether `ticket` can be the record of the ticket of `key`: it
    /// stands in the key's band. No record says nothing against it.
    #[inline(always)]
    fn own(key: &Key, ticket: Option<&Ticket>) -> bool {
        ticket.is_none_or(|ticket| key.0 == Reverse(ticket.band))
    }

    /// Every way into the order comes here: the ticket of `key` joined,
    /// and `asked` is the request that filed it.
    #[inline(always)]
    fn joined(key: &Key, asked: &Asked<'_>) {
        debug_assert_eq!(key.0, Reverse(asked.band), "another band's request");
    }

    /// Every way out of the order comes here: the ticket of `key` left,
    /// and `ticket` is its record, where the file holds one.
    #[inline(always)]
    fn left(key: &Key, ticket: Option<&Ticket>) {
        debug_assert!(Self::own(key, ticket), "another band's record");
    }

    /// The ticket of `key` joins the order: `asked` is the request that
    /// files it.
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
    /// age ([`super::File::pass`]), and a tenant would pass a starved
    /// ticket behind it. It joins none, and the ring gives no turn while
    /// it is the band's earliest. So every ticket behind a band's
    /// earliest one that stands in a line waited no longer than it.
    ///
    /// Apart from [`Self::join`], which keeps the one call of the
    /// arrivals' insert: with a second call of it here the compiler laid
    /// neither in line, and every ticket's filing paid 27 instructions or
    /// more for that, counted with Callgrind.
    ///
    /// The rings hear nothing of a turn by arrival
    /// ([`Self::leave_first`]), so they may hold tickets that wait no
    /// more. The ticket that joins waits, and stands in no line yet: of
    /// the others that wait, each stands in one line at the most. So
    /// rings that hold twice the waiting tickets less one hold as many
    /// that wait no more as tickets wait, or more, and drop them first
    /// ([`Self::keep_lined`]). The rings then hold fewer than twice the
    /// tickets that wait, behind every filing.
    pub(super) fn join_line(&mut self, key: &Key, tenant: u64) {
        debug_assert!(self.arrivals.contains(key), "a ticket that waits no more");
        // Filed ahead of a ticket of its band: it joins no line.
        if (self.arrivals.range(key..).nth(1)).is_some_and(|behind| behind.0 == key.0) {
            return;
        }
        let most = (2 * self.arrivals.len()).saturating_sub(1);
        let rings = self.tenants.as_deref();
        if rings.is_some_and(|rings| rings.len() >= most) {
            self.keep_lined();
        }
        let rings = self.tenants.get_or_insert_default();
        rings.file(key.0 .0, key.1, tenant);
    }

    /// The rings drop every ticket that waits no more: one that the
    /// arrivals hold no more.
    fn keep_lined(&mut self) {
        let arrivals = &self.arrivals;
        if let Some(rings) = self.tenants.as_deref_mut() {
            rings.keep(|band, id| arrivals.contains(&(Reverse(band), id)));
        }
    }

    /// The ticket of `key` leaves its tenant's line, where it stands in
    /// one: it waits no more. A ticket that leaves the order by its key
    /// comes here ([`Self::leave_in_line`]). So does one that a pass met
    /// at the front of its line: its turn came as the order's first
    /// ticket ([`Self::leave_first`]), which tells the rings nothing.
    pub(super) fn gone(&mut self, key: &Key) {
        if let Some(rings) = self.tenants.as_deref_mut() {
            rings.leave(key.0 .0, key.1);
        }
    }

    /// The ticket of `key` leaves the order: `ticket` is its record. In
    /// an order that keeps rings it leaves out of line
    /// ([`Self::leave_in_line`]).
    #[inline(always)]
    pub(super) fn leave(&mut self, key: &Key, ticket: &Ticket) {
        if self.tenants.is_some() {
            return self.leave_in_line(key, ticket);
        }
        self.arrivals.remove(key);
        Self::left(key, Some(ticket));
    }

    /// [`Self::leave`] in an order that keeps rings: the ticket leaves
    /// its tenant's line too ([`Self::gone`]).
    #[cold]
    #[inline(never)]
    fn leave_in_line(&mut self, key: &Key, ticket: &Ticket) {
        self.arrivals.remove(key);
        Self::left(key, Some(ticket));
        self.gone(key);
    }

    /// The order's first ticket leaves it: `ticket` is its record, where
    /// the file holds one.
    ///
    /// The key that leaves is read off the removal. A use of it in every
    /// build changed how the compiler lays the loop of a turn, and each
    /// turn paid five instructions, counted with Callgrind. So the record
    /// is checked here, in a debug build alone, as [`Self::left`] checks
    /// it.
    ///
    /// The rings hear nothing of it. One test for them here, in the tail
    /// of a turn's loop, cost each turn of every order eight
    /// instructions, counted with Callgrind. A ticket that stood in a
    /// line stays there until a pass drops it ([`Self::gone`]), or the
    /// rings drop what waits no more ([`Self::keep_lined`]).
    #[inline(always)]
    pub(super) fn leave_first(&mut self, ticket: Option<&Ticket>) {
        let first = self.arrivals.pop_first();
        debug_assert!(
            first.is_none_or(|key| Self::own(&key, ticket)),
            "another band's record"
        );
    }

    /// Only the tickets that wait still stay, by their records in
    /// `tickets`: the pass of a pushed document, and of the file's close.
    /// Each ticket that goes leaves with its record, where the file holds
    /// one, as by [`Self::leave`]. Answers how many went. The rings keep
    /// the tickets that wait still ([`Self::keep_lined`]), and rings that
    /// then hold none go: the order keeps rings again from its next
    /// ticket that joins a line.
    pub(super) fn keep_waiting(&mut self, tickets: &FxHashMap<u64, Ticket>) -> usize {
        let before = self.arrivals.len();
        self.arrivals.retain(|key| {
            let ticket = tickets.get(&key.1);
            let waits = ticket.is_some_and(|ticket| ticket.stands == Stands::Waiting);
            if !waits {
                Self::left(key, ticket);
            }
            waits
        });
        self.keep_lined();
        self.tenants.take_if(|rings| rings.is_empty());
        before - self.arrivals.len()
    }

    /// The order's first ticket: the earliest of its highest band.
    #[inline(always)]
    pub(super) fn first(&self) -> Option<&Key> {
        self.arrivals.first()
    }

    /// Whether no ticket waits.
    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.arrivals.is_empty()
    }

    /// The tickets of `run`, in the order.
    #[inline(always)]
    pub(super) fn range(&self, run: impl RangeBounds<Key>) -> Range<'_, Key> {
        self.arrivals.range(run)
    }
}

/// One look of a pass: what an order answers where the pass asks it for
/// its band's next ticket ([`Chooses::next`]).
pub(super) enum Look<'t> {
    /// The next ticket to try, by its key: the pass books its part, and
    /// the ticket takes its turn where the part books.
    Take(Key, &'t mut Ticket),
    /// No ticket by this look: the pass asks again.
    Past,
    /// The ticket of this key stands in the order's own data and waits no
    /// more: the pass has the order drop it ([`Order::gone`]), and asks
    /// again.
    Gone(Key),
    /// The pass is over.
    End,
}

/// The order of one band's tickets (its queue's `order`), over one pass: the
/// one thing that the pass asks ([`super::File::pass`]). One type an
/// order, which keeps where its pass stands.
pub(super) trait Chooses: Sized {
    /// Whether the order gives every turn of its band, the earliest
    /// ticket's too: what the entries say of its word
    /// ([`BandTerms::every_turn`](crate::engine::framework::admission::BandTerms::every_turn)).
    /// The pass of such an order goes ahead of the earliest ticket's own
    /// turn, and asks that ticket its age first. While it is starved the
    /// band is `fifo`, and the order is asked nothing.
    const EVERY_TURN: bool;

    /// Where a pass over `band` of `order` starts. It is read ahead of
    /// the pass's turns: a turn takes its key out of the order.
    fn start(order: &Order, band: i32) -> Self;

    /// The band's next ticket by the order: one look. The order reads the
    /// ticket in `tickets` and hands it back in hand, so a look is one
    /// lookup. A look writes no sum: the pass's booking judges again.
    ///
    /// Each look consumes at least one ticket of the order's reach,
    /// whatever it answers: the pass asks again behind every answer but
    /// [`Look::End`], with no bound of its own, under the file's lock.
    fn next<'t>(
        &mut self,
        order: &Order,
        tickets: &'t mut FxHashMap<u64, Ticket>,
        room: &dyn Room,
        asks: Asks,
    ) -> Look<'t>;

    /// Hears what became of the ticket of `key`, the last one the order
    /// gave: whether its part booked, and its turn came. An order whose
    /// next look stands past that ticket either way needs no word of it.
    fn went(&mut self, _order: &mut Order, _key: Key, _booked: bool) {}
}
