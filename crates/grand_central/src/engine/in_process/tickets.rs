//! The tickets an admission holds in a host's own process.
//!
//! A request of a held band that finds no room takes a ticket
//! ([`Tickets::admit`]), and its host waits for the ticket's turn
//! ([`Waiter::ended`]). The tickets of one admission and one model stand in
//! one order: the higher band first, then the earlier arrival. Only the
//! first takes a turn, where its part fits every load limit. The turn books
//! that part in the same step ([`Room::book`]), so the room a load report
//! opens is handed out once. One ticket goes ahead of that order: the first
//! of an entry that waited the age the entry states, a starved
//! one ([`File::starved`]). And where the order's first ticket does not
//! fit, an entry whose order is `first-fit` lets the earliest ticket of its
//! band that fits go ([`File::chosen`]). An entry whose order is
//! `tenant-fair` gives the turns of its band to tenants in a ring, ahead
//! of the band's earliest ticket ([`TenantFair`]). One whose order is
//! `smallest-first` gives them to the band's smallest ticket that fits
//! ([`SmallestFirst`]).
//!
//! Under a controller the request's host is a gateway, and nobody waits on
//! the ticket here. Its turn is listed for the gateway that holds it
//! ([`Turned`]), and that gateway's session tells it. The gateway's own
//! engine keeps such a ticket in a file beside this one (`asked`), and
//! the same calls take both.
//!
//! The file is the engine's, for its life: a ticket stays with the
//! admission of its name where a later document is put in force
//! ([`Tickets::applied`]). It stands under one lock. A request outside
//! the held bands never takes it, and a request of a held band takes it
//! only where a load limit is crossed or a ticket waits ([`LoadLimits::open`]).
//!
//! **A turn's booking and its document.** The file outlives each
//! document, and a turn books on the room of one. So a turn names the
//! room it booked on ([`Room::number`]): its booking is handed to its
//! request, or ended, on that room alone. The orders are woken on the
//! rooms of the document the file last heard put in force
//! ([`Tickets::applied`]). A call that is lent an earlier document
//! takes no ticket whose turn came off the file, since it could not end
//! that turn's booking on the load limits in force: a request decided under
//! one passes with nothing booked, and a ticket given up under one ends
//! at the upkeep.
//!
//! **One end a ticket.** A ticket is counted once ([`Room::ended`]): at
//! the ask that takes its turn up, at its longest wait, at the close,
//! where its host gives it up, or where no ask took its turn up. The
//! close counts every ticket on file, a turn that stands among them. A
//! ticket that a later document holds no more is counted where that
//! document is applied, as a turn: an ask that hands the ticket back
//! behind it counts none. Its wait runs from its issue to the instant
//! its waiting ended: its turn, its longest wait, the close or the
//! give-up.
//! A turn that came to its ticket starved is counted as aged, in a
//! turn's place ([`Counts::Aged`]).
//! The count goes to the room in force, and for a ticket the document
//! holds no more to its admission's name, where that stands in the
//! document ([`Rooms::unheld`]): a name keeps its counts through a push
//! to `count-only`. A ticket whose admission left the document has no row
//! to be counted in.
//! A ticket that a call lent an earlier document leaves on file is
//! counted where the upkeep ends it: as abandoned where its turn came,
//! and as waited out otherwise.

#[cfg(feature = "controller")]
use std::sync::atomic::AtomicU64;
use std::{
    cell::Cell,
    cmp::Reverse,
    collections::BTreeSet,
    future::Future,
    ops::Deref,
    sync::{
        atomic::{fence, AtomicBool, AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::{Mutex, MutexGuard};
use rustc_hash::FxHashMap;
use tokio::sync::Notify;
use tracing::info;

use self::{
    best_fit::BestFit,
    first_fit::FirstFit,
    order::{Asks, Chooses, Look, Order, Starved},
    smallest_first::SmallestFirst,
    tenant_fair::TenantFair,
};
use super::{document::InForce, put_out, unplaced::Turn, InProcess};
#[cfg(feature = "follower")]
use crate::tracking::lease::ReleaseReason;
use crate::{
    document::spec::QueueOrder,
    engine::{
        framework::admission::{
            booked::{Booked, Left, Measure, Under},
            put_out::Carried,
            BandEntries, BandTerms, LoadLimits, Part, TicketEnd, DECODES,
        },
        view::Phase,
    },
    store::{membership, GatewayId},
    tracking::lease::{LeaseId, DISPATCH_TTL},
};

#[cfg(feature = "follower")]
mod asked;
mod best_fit;
mod first_fit;
mod order;
mod smallest_first;
mod tenant_fair;
#[cfg(feature = "follower")]
pub(in crate::engine::in_process) use asked::Again;

// An order's type and the entries say one thing of its turns.
const _: () = assert!(FirstFit::EVERY_TURN == BandTerms::every_turn(QueueOrder::FirstFit));
const _: () = assert!(BestFit::EVERY_TURN == BandTerms::every_turn(QueueOrder::BestFit));
const _: () =
    assert!(SmallestFirst::EVERY_TURN == BandTerms::every_turn(QueueOrder::SmallestFirst));
const _: () = assert!(TenantFair::EVERY_TURN == BandTerms::every_turn(QueueOrder::TenantFair));

/// One admission's load limits over one model's pools, as the document in force
/// keeps them, and what that document says of the admission's tickets.
pub(crate) trait Room {
    /// Whether the admission holds `band`.
    fn holds(&self, band: i32) -> bool;
    /// Books `part` on the load limits of `pools` where it fits every load
    /// limit, none of them crossed: whether it stands booked. `band` is the
    /// band of the part's request: it reads each load limit's ceiling less
    /// the reserves of the entries over it. A starved ticket books as the
    /// highest band, under no reserve.
    fn book(&self, part: Part, pools: u8, band: i32) -> bool;
    /// Whether `part` would stand booked on the load limits of `pools`
    /// now, with no sum written: the look that a turn takes at a ticket
    /// which may pass an earlier one. `band` is the band of the part's
    /// request, as [`Self::book`] reads it. Every room answers it itself:
    /// a look that said no by default would turn `first-fit` into `fifo`
    /// with no word.
    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool;
    /// The measure of a turn of `band`: the tightest load limit that sizes
    /// a request, as the turn finds it, with its room for a part of the
    /// band ([`Measure`]). The pass of a band that says `best-fit` reads
    /// it once a turn, and sets each candidate's part against it. A pass
    /// of `first-fit` reads it behind its first look. It writes no sum.
    /// Every room answers it itself, as it answers a look.
    fn measure(&self, band: i32) -> Measure;
    /// Ends such a booking.
    fn unbook(&self, part: Part, pools: u8);
    /// Whether a pool of the load limits holds no worker at all.
    fn unstaffed(&self) -> bool;
    /// Whether no list of a pool of the load limits stands, said once a pass
    /// of the load limits: its host holds a list that no request asked yet.
    fn unlisted(&self) -> bool;
    /// The room's number, which no other room of the process has: a
    /// turn names the room it booked on by it.
    fn number(&self) -> u64;
    /// Says whether a ticket waits: the word a held band reads first.
    fn waits(&self, any: bool);
    /// The admission's longest wait, its cap and its retry range.
    fn terms(&self) -> Terms;
    /// What the entries of the admission's hold say of their bands'
    /// tickets: a band's own longest wait, its own cap, and the age at
    /// which its first ticket is starved. None where the document's queues
    /// give no entry.
    fn entries(&self) -> &BandEntries {
        &BandEntries::NONE
    }
    /// Counts one ticket of `band` that ended so, behind a wait of
    /// `waited`.
    fn ended(&self, band: i32, end: TicketEnd, waited: Duration);
    /// Puts one placed request out for an arrival of `band` that takes a
    /// ticket, whose part `part` books the pools `pools`: whether one was
    /// put out. A room puts a request out only under an entry
    /// that gives the arrival's band the right. Every room answers it
    /// itself, as it answers a look ([`Self::candidate`]).
    fn put_out(&self, part: Part, pools: u8, band: i32) -> bool;
    /// What an arrival of `band` has to do behind the filing of its ticket
    /// ([`Tickets::sought`]), read with no lock: whether its own request may
    /// be listed where it takes its turn up, and whether a request stands
    /// listed that it may put out. Every room answers it itself.
    fn sought(&self, band: i32) -> (bool, bool);
    /// A request of `band` takes its ticket's turn up, with the part `part`
    /// booked on the pools `pools` of this room: a room that lists the
    /// placed requests is told so, and lists this request where its host
    /// waits for it. `carried` is what that listing keeps for a put-back:
    /// the seed of the ask that takes the turn up, how long the ticket
    /// waited, and the count that the ticket kept of its request's first
    /// call.
    fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried);
    /// The load limits of this room, where the room of a request put out
    /// is owed to the order: its placement ended, and no ticket took the
    /// room in that call ([`Tickets::handed`]). Each call takes one room
    /// that is owed. Every room answers it itself.
    fn owing(&self) -> Option<&LoadLimits>;
}

/// A room read through what lends it.
impl<P: Deref<Target: Room>> Room for P {
    fn holds(&self, band: i32) -> bool {
        (**self).holds(band)
    }

    fn book(&self, part: Part, pools: u8, band: i32) -> bool {
        (**self).book(part, pools, band)
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        (**self).candidate(part, pools, band)
    }

    fn measure(&self, band: i32) -> Measure {
        (**self).measure(band)
    }

    fn unbook(&self, part: Part, pools: u8) {
        (**self).unbook(part, pools);
    }

    fn unstaffed(&self) -> bool {
        (**self).unstaffed()
    }

    fn unlisted(&self) -> bool {
        (**self).unlisted()
    }

    fn number(&self) -> u64 {
        (**self).number()
    }

    fn waits(&self, any: bool) {
        (**self).waits(any);
    }

    fn terms(&self) -> Terms {
        (**self).terms()
    }

    fn entries(&self) -> &BandEntries {
        (**self).entries()
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        (**self).ended(band, end, waited);
    }

    fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
        (**self).put_out(part, pools, band)
    }

    fn sought(&self, band: i32) -> (bool, bool) {
        (**self).sought(band)
    }

    fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
        (**self).took_turn(part, pools, band, carried);
    }

    fn owing(&self) -> Option<&LoadLimits> {
        (**self).owing()
    }
}

/// A model's load limits, as the file's room.
impl Room for LoadLimits {
    fn holds(&self, band: i32) -> bool {
        Self::holds(self, band)
    }

    fn book(&self, part: Part, pools: u8, band: i32) -> bool {
        counted::<Books>(self, part, pools, band)
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        counted::<Looks>(self, part, pools, band)
    }

    fn measure(&self, band: i32) -> Measure {
        // The band's own ceiling, as a look judges a part under it: the
        // level is zero where no entry reserves.
        Self::measure(self, self.hold().entries.level_of(band))
    }

    fn unbook(&self, part: Part, pools: u8) {
        Self::unbook(self, part, pools);
    }

    fn unstaffed(&self) -> bool {
        Self::unstaffed(self)
    }

    fn unlisted(&self) -> bool {
        Self::unlisted(self)
    }

    fn number(&self) -> u64 {
        Self::number(self)
    }

    fn waits(&self, any: bool) {
        Self::waits(self, any);
    }

    fn terms(&self) -> Terms {
        let hold = self.hold();
        Terms {
            queue_timeout: Duration::from_millis(hold.queue_timeout_ms.into()),
            queue_size: hold.queue_size,
            retry_after: hold.retry_after_s,
        }
    }

    fn entries(&self) -> &BandEntries {
        &self.hold().entries
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        Self::ended(self, band, end, waited);
    }

    fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
        Self::put_out(self, part, pools, band).is_some()
    }

    fn sought(&self, band: i32) -> (bool, bool) {
        Self::sought(self, band)
    }

    /// Load limits that price no send keep no booking past the answer
    /// ([`LoadLimits::prices_sends`]): a request that takes its turn up
    /// there holds no part, and is offered to no list, as one that fits at
    /// the step is not.
    fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
        if self.prices_sends() {
            put_out::offer(self, part, pools, band, carried);
        }
    }

    fn owing(&self) -> Option<&LoadLimits> {
        let list = self.put_out_list()?;
        list.take_owed().then_some(self)
    }
}

/// The room of a request that was put out, as the order of its admission
/// and model takes it ([`Tickets::handed`]): the load limits, with one
/// booking that passes over a crossed load limit
/// ([`LoadLimits::book_handed`]). The first ticket that the order's own
/// rule gives a turn takes that booking, and every ticket behind it is
/// refused: one request left, and one enters.
struct Handed<'r> {
    room: &'r LoadLimits,
    /// Whether the one booking is still to take.
    left: Cell<bool>,
}

impl Handed<'_> {
    /// Has `J` judge `part` with no word of the latch, as [`counted`] has
    /// it judged with one: while the one booking is still to take.
    fn judged<J: Judges>(&self, part: Part, pools: u8, band: i32) -> bool {
        self.left.get() && counted::<J>(self.room, part, pools, band)
    }
}

impl Room for Handed<'_> {
    fn holds(&self, band: i32) -> bool {
        self.room.holds(band)
    }

    fn book(&self, part: Part, pools: u8, band: i32) -> bool {
        let booked = self.judged::<BooksHanded>(part, pools, band);
        if booked {
            self.left.set(false);
        }
        booked
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        self.judged::<LooksHanded>(part, pools, band)
    }

    fn measure(&self, band: i32) -> Measure {
        Room::measure(self.room, band)
    }

    fn unbook(&self, part: Part, pools: u8) {
        self.room.unbook(part, pools);
    }

    fn unstaffed(&self) -> bool {
        self.room.unstaffed()
    }

    fn unlisted(&self) -> bool {
        self.room.unlisted()
    }

    fn number(&self) -> u64 {
        self.room.number()
    }

    fn waits(&self, any: bool) {
        self.room.waits(any);
    }

    fn terms(&self) -> Terms {
        Room::terms(self.room)
    }

    fn entries(&self) -> &BandEntries {
        &self.room.hold().entries
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        self.room.ended(band, end, waited);
    }

    /// No arrival asks this room: it stands for one pass of an order.
    fn put_out(&self, _: Part, _: u8, _: i32) -> bool {
        false
    }

    fn sought(&self, _: i32) -> (bool, bool) {
        (false, false)
    }

    fn took_turn(&self, _: Part, _: u8, _: i32, _: Carried) {}

    /// What this room is handed for is not owed again by it.
    fn owing(&self) -> Option<&LoadLimits> {
        None
    }
}

/// The booking of the room of a request put out
/// ([`LoadLimits::book_handed`]).
struct BooksHanded;

impl Judges for BooksHanded {
    fn judge(load_limits: &LoadLimits, part: impl Booked, pools: u8) -> bool {
        load_limits.book_handed(part, pools)
    }
}

/// The look at the room of a request put out
/// ([`LoadLimits::candidate_handed`]).
struct LooksHanded;

impl Judges for LooksHanded {
    fn judge(load_limits: &LoadLimits, part: impl Booked, pools: u8) -> bool {
        load_limits.candidate_handed(part, pools)
    }
}

/// What judges a ticket's part once [`counted`] said which kind of part it
/// is: the booking, or the look that writes no sum.
trait Judges {
    /// Whether `part` holds on the load limits of `pools`.
    fn judge(load_limits: &LoadLimits, part: impl Booked, pools: u8) -> bool;
}

/// The booking ([`LoadLimits::book`]).
struct Books;

impl Judges for Books {
    fn judge(load_limits: &LoadLimits, part: impl Booked, pools: u8) -> bool {
        load_limits.book(part, pools)
    }
}

/// The look ([`LoadLimits::candidate`]).
struct Looks;

impl Judges for Looks {
    fn judge(load_limits: &LoadLimits, part: impl Booked, pools: u8) -> bool {
        load_limits.candidate(part, pools)
    }
}

/// Has `J` judge a ticket's `part` as `load_limits` count it for a request
/// of `band`. The room's booking and its look share this one dispatch, so
/// a look judges a part as the booking behind it counts it.
fn counted<J: Judges>(load_limits: &LoadLimits, part: Part, pools: u8, band: i32) -> bool {
    // A band that an entry's reserve lies over is counted under its own
    // ceiling. An admission that reserves nothing pays this one test.
    let entries = &load_limits.hold().entries;
    if entries.reserves() {
        let level = entries.level_of(band);
        return if load_limits.sized() {
            let part = Left(part);
            J::judge(load_limits, Under { part, level }, pools)
        } else {
            J::judge(load_limits, Under { part, level }, pools)
        };
    }
    // The load limits say which kind of part a ticket's is. One that
    // load limits of another term issued, kept across a pushed
    // document, states no tokens left to prefill: such load limits
    // count it whole.
    if load_limits.sized() {
        return J::judge(load_limits, Left(part), pools);
    }
    J::judge(load_limits, part, pools)
}

/// The document in force, as the file asks it for an order's room.
pub(crate) trait Rooms {
    /// The room as the document lends it.
    type Room<'a>: Room
    where
        Self: 'a;

    /// The room of `admission` for `model`, whose requests book the pools
    /// `pools`: `None` where the document holds no request of the two,
    /// since the name left it, no binding of the model names it, or it is
    /// on under `enforce` no more.
    fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<Self::Room<'a>>;

    /// The number of the document put in force: a later one's is the
    /// higher. A document held for a profile a request names says the
    /// number of the one it is held beside.
    fn number(&self) -> u64;

    /// Counts one ticket of `admission`'s band `band` that the document
    /// holds no more: it ended so, behind a wait of `waited`. The count
    /// is the name's, where an admission of that name is on in the
    /// document, in either mode: a push that ends a hold keeps the name's
    /// counts. A name that left the document counts nothing.
    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration);
}

/// What an admission says of its tickets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Terms {
    /// The longest a ticket waits (a queue's `timeout_ms`).
    pub queue_timeout: Duration,
    /// The most tickets the admission holds in one host (the scheduler's cap).
    pub queue_size: u16,
    /// The range a refusal's retry hint is drawn from (the scheduler's
    /// `retry_after_s`).
    pub retry_after: (u16, u16),
}

impl Terms {
    /// A refusal's retry hint: a second of the range, drawn by its
    /// request's seed, so the requests refused together come back apart.
    pub(crate) fn hint(&self, seed: u64) -> u16 {
        let (min, max) = self.retry_after;
        let span = u64::from(max.saturating_sub(min)) + 1;
        min.saturating_add(u16::try_from(seed % span).unwrap_or(0))
    }
}

/// A request of a held band, as its decision states it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Asked<'a> {
    /// The admission its binding names.
    pub admission: &'a str,
    /// Its model.
    pub model: &'a str,
    /// Its priority band.
    pub band: i32,
    /// Its part of a load limit: the request and its prompt's tokens.
    pub part: Part,
    /// The pools it books: a plan's one, or a pair's two.
    pub pools: u8,
    /// Its seed.
    pub seed: u64,
    /// Its tenant's fingerprint, as its facts state it
    /// ([`RequestFacts::tenant`](crate::engine::view::RequestFacts::tenant)):
    /// zero for a request of no tenant. A ticket filed under an entry
    /// that says `tenant-fair` joins the line of that tenant
    /// ([`File::lines_up`]).
    pub tenant: u64,
    /// The ticket it carries, at its turn.
    pub ticket: Option<u64>,
    /// The longest wait a request that hands a ticket back was told with
    /// that ticket: a ticket it takes again waits that long at most, from
    /// its own issue. What the request waited already is not taken off.
    /// `None` for a host's request that carries no ticket. The file's own
    /// filing of a request that was put back carries none, and states the
    /// wait that is left to it ([`Tickets::put_back`]).
    pub wait_left: Option<Duration>,
    /// The word a ticket's number is minted under: the bit of a host's
    /// own ids in a host's own process, as a lease's id bears it
    /// ([`LeaseId::OWN`](crate::tracking::lease::LeaseId::OWN)), and a
    /// controller's term in the half over the count ([`number`]). The
    /// file's own filing of a request that was put back states a word of
    /// its own ([`PUT_BACK`]).
    pub minted_under: u64,
    /// Whether the request's host holds requests. A controller says no
    /// for a frame that does not say so, and for a gateway whose session
    /// takes no ticket. Such a request is refused where it would be
    /// held, as at the cap.
    pub holds: bool,
    /// The gateway whose request it is: the one principal of a host's own
    /// process, and under a controller the gateway that asks. A ticket is
    /// its gateway's: no other gateway's request passes on it, and no
    /// other gives it up.
    pub gateway: GatewayId,
    /// The leading blocks of its prompt that a worker held where its call
    /// took the estimate of its uncached tokens, as its facts state them
    /// ([`RequestFacts::held_blocks`](crate::engine::view::RequestFacts::held_blocks)):
    /// the count that a ticket it takes keeps for the ask at its turn
    /// ([`Tickets::held_blocks`]). Zero where its call took no estimate.
    pub held_blocks: u16,
}

/// The number of a ticket minted under `word`, the `issued`-th its file
/// issues. A host's own word keeps the count under its bits, from one: a
/// new arrival's number bears [`ARRIVED`] over it, and the number of a
/// request that was put back does not ([`PUT_BACK`]). A controller's term
/// stands in the half over the count, as in a lease's id
/// ([`LeaseId::MINTED_UNDER`]), and its count starts behind `base`, the
/// draw of the file's run ([`File::base`]). So the count keeps its low
/// half: a term mints 2^32 numbers before one repeats. A term is 1 or
/// more, so no number is 0.
const fn number(word: u64, issued: u64, base: u64) -> u64 {
    if word == LeaseId::OWN {
        word | ARRIVED | issued
    } else if word == PUT_BACK {
        LeaseId::OWN | issued
    } else {
        word | (base.wrapping_add(issued) & COUNT)
    }
}

/// The half of a number under a controller's term: its count.
const COUNT: u64 = (1 << LeaseId::MINTED_UNDER) - 1;

/// The bit, under the bit of a host's own ids, of a number that a host
/// under a controller mints itself: the ticket of a request whose first
/// ask got no answer. The engine's own file counts its numbers below it.
pub(super) const UNANSWERED: u64 = 1 << 62;

/// The bit, under [`UNANSWERED`], of a number that the engine's own file
/// mints for a new arrival of a host's own process. The number of a
/// request that was put back bears a host's own bit and not this one. An
/// order stands by band and number, so such a ticket stands ahead of every
/// arrival's ticket of its band, whichever was filed first, and the
/// earlier of two that were put back stands first.
const ARRIVED: u64 = 1 << 61;

/// The word that the file's own filing of a request that was put back
/// states, where a host states the bit of its own ids and a controller its
/// term ([`Asked::minted_under`]): no host states it, and no term is so
/// low. Its number bears a host's own bit over the file's count, with no
/// [`ARRIVED`] ([`number`]).
const PUT_BACK: u64 = 1;

/// Whether `id` is the number of a request that was put back: one of a
/// host's own ids that the engine's own file minted with no [`ARRIVED`]
/// ([`PUT_BACK`]). No ticket of its band passes such a ticket
/// ([`File::chosen`]), and its request is listed no more
/// ([`Tickets::applied`]). The number says so from the instant its ticket
/// is filed, under the hold of the file's lock that files it: a word
/// written to the record behind that hold would leave a pass on another
/// thread one look at the ticket as any other.
const fn put_back(id: u64) -> bool {
    id & (LeaseId::OWN | UNANSWERED | ARRIVED) == LeaseId::OWN
}

/// Whether `id` is a number a host minted so: one of a host's own ids
/// that bears [`UNANSWERED`]. The engine's own file never issued it, and
/// its host counted the request `held` at that mint. A request whose
/// controller's ticket followed such a ticket states a number of the
/// kind that names no ticket, and that mint counted it too.
pub(super) const fn unanswered(id: u64) -> bool {
    let both = LeaseId::OWN | UNANSWERED;
    id & both == both
}

/// Whether `id` is a number the engine's own file issued: one of a host's
/// own ids that bears no [`UNANSWERED`]. No word of the file of a
/// controller's tickets ends such a ticket: the engine's hold takes it at
/// its turn.
#[cfg(feature = "follower")]
pub(super) const fn engines(id: u64) -> bool {
    let both = LeaseId::OWN | UNANSWERED;
    id & both == LeaseId::OWN
}

/// Whether an older leader minted the number `id`, as the leader that
/// mints under `word` reads it: a term of 1 or more stands over the
/// number's count, under that leader's own. A host's own word is no
/// leader's, and a number that bears the bit of a gateway's own ids is
/// over every term.
const fn of_an_older_term(id: u64, word: u64) -> bool {
    word & LeaseId::OWN == 0 && id >> LeaseId::MINTED_UNDER != 0 && id < word
}

/// What the file answers a request of a held band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admitted {
    /// The profile decides a request that is no new arrival: at the turn
    /// of the ticket it states, or as a request of an earlier document.
    /// `booked` is the part that stands booked for it and the pools it
    /// stands on, and its caller ends that booking: the part the turn
    /// booked, whatever size the request states then.
    Passed {
        /// The part booked and its pools: `None` where nothing is booked.
        booked: Option<(Part, u8)>,
    },
    /// The profile decides a new arrival: a request that states no ticket,
    /// or one that is not its own here. `booked` is the request's own part
    /// and the pools it stands on, and its caller ends that booking. The
    /// hold counts this pass, whatever ticket the request stated but one
    /// its host minted itself ([`unanswered`]).
    Arrived {
        /// The part booked and its pools: `None` at a pool with no worker.
        booked: Option<(Part, u8)>,
    },
    /// The request takes a ticket.
    Held {
        /// The ticket's number.
        id: u64,
        /// The longest wait left to it, in microseconds.
        max_wait_micros: u32,
        /// Whether the file filed the ticket at this ask: a new arrival's,
        /// under a number of its own or one an older leader minted. The
        /// hold counts a held request by this word. `false` for the
        /// request's own ticket, which waits on and was counted where it
        /// was filed.
        filed: bool,
    },
    /// The admission holds as many tickets as its cap, or the entry of the
    /// request's band holds its own. The request is refused alike under
    /// either cap.
    Full {
        /// The refusal's retry hint.
        retry_after_secs: u16,
        /// Whether the band's entry refused alone: its own `queue_size`
        /// tickets wait while the admission's hold has room, and the
        /// request's host holds requests. The hold counts such a refusal
        /// by itself
        /// ([`Judged::BandFull`](crate::engine::framework::admission::Judged::BandFull)).
        /// `false` where the admission's cap stands reached too: a larger
        /// cap of the entry's would not have held the request.
        band_alone: bool,
    },
    /// The step is closed.
    Closed {
        /// The refusal's retry hint.
        retry_after_secs: u16,
    },
}

/// A request that an arrival put out ahead of its first byte, as its
/// listing hands it to the file ([`Tickets::put_back`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct PutBack<'a> {
    /// The load limits that listed the request: its admission's, of the
    /// document that placed it.
    pub room: &'a LoadLimits,
    /// The load limits that the document in force lends for the request,
    /// where that document still holds its band: the ones its ticket waits
    /// on. They are [`Self::room`] itself while no document was pushed.
    pub lent: Option<&'a LoadLimits>,
    /// Its model.
    pub model: &'a str,
    /// Its band.
    pub band: i32,
    /// Its part, as it stood booked, and the pools that part books.
    pub part: Part,
    pub pools: u8,
    /// What its listing kept of its first decision.
    pub carried: Carried,
}

/// What the file answers a request that was put out
/// ([`Tickets::put_back`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Back {
    /// The request waits again, on this ticket.
    Filed {
        /// The ticket's number.
        id: u64,
        /// The longest wait left to it, in microseconds.
        max_wait_micros: u32,
    },
    /// No ticket is filed: the step is closed, or the admission holds as
    /// many tickets as a file counts.
    Refused,
    /// The call was lent an earlier document than the file last heard put
    /// in force: its caller asks once more, under the document in force.
    Earlier,
}

/// How a ticket's wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Its turn came.
    Now,
    /// The step was closed.
    Closed {
        /// The refusal's retry hint.
        retry_after_secs: u16,
    },
    /// Its longest wait passed.
    Late,
}

/// The word of a waiter whose ticket's turn came.
const NOW: u32 = 1;
/// The word of a waiter the close ended, under its retry hint.
const CLOSED: u32 = 2;

/// What a ticket's host waits on.
#[derive(Debug)]
pub(crate) struct Waiter {
    /// 0 while the ticket waits, then how its wait ended: [`NOW`], or
    /// [`CLOSED`] with the retry hint above its low byte.
    end: AtomicU32,
    wake: Notify,
    /// The instant the ticket's longest wait passes.
    deadline: Instant,
    /// The request's seed and the terms its ticket was issued under: a
    /// refusal of a ticket that left the file draws its hint from them.
    seed: u64,
    terms: Terms,
    /// Whether a host's wait read the ticket's turn
    /// ([`InProcess::turn_of`]): that host takes the turn up by its next
    /// ask. A turn that no wait read is nobody's to take up
    /// ([`Tickets::give_up_untaken`]).
    taken: AtomicBool,
}

impl Waiter {
    fn end(&self, word: u32) {
        self.end.store(word, Ordering::Release);
        // A word said ahead of the host's first poll keeps its permit.
        self.wake.notify_one();
    }

    /// A host's wait read the ticket's turn ([`Self::taken`]).
    fn take(&self) {
        self.taken.store(true, Ordering::Release);
    }

    /// The ticket's turn came, at the word of the controller that issued
    /// it: the reader of the host's session says it. `false` where the
    /// wait had ended already, by any word: this waiter takes no turn, and
    /// the word that ended it stands.
    #[cfg(feature = "follower")]
    pub(crate) fn turned(&self) -> bool {
        let waited = self
            .end
            .compare_exchange(0, NOW, Ordering::AcqRel, Ordering::Acquire);
        if waited.is_ok() {
            // A word said ahead of the host's first poll keeps its permit.
            self.wake.notify_one();
        }
        waited.is_ok()
    }

    fn read(&self) -> Option<Wait> {
        match self.end.load(Ordering::Acquire) {
            0 => None,
            NOW => Some(Wait::Now),
            closed => Some(Wait::Closed {
                retry_after_secs: u16::try_from(closed >> 8).unwrap_or(u16::MAX),
            }),
        }
    }

    /// The hint of a refusal the file no longer draws: by the terms the
    /// ticket was issued under.
    pub(crate) fn hint(&self) -> u16 {
        self.terms.hint(self.seed)
    }

    /// Ends at the ticket's turn, at the close, or where its longest wait
    /// passes: the wait arms the one timer, on the runtime it is polled
    /// in.
    pub(crate) async fn ended(&self) -> Wait {
        let late = tokio::time::sleep_until(tokio::time::Instant::from_std(self.deadline));
        tokio::pin!(late);
        loop {
            let woken = self.wake.notified();
            if let Some(end) = self.read() {
                return end;
            }
            tokio::select! {
                () = woken => {}
                () = &mut late => return self.read().unwrap_or(Wait::Late),
            }
        }
    }
}

/// A listed turn's place: the instant the turn came, then its ticket's
/// band from the highest, then the ticket's number. So the list reads in
/// the order the turns came, and the turns of one instant in the order
/// their tickets waited in.
type Place = (Instant, Reverse<i32>, u64);

/// The tickets of one gateway whose turn came, until the gateway's session
/// with its controller takes them, and the word that session waits on. A
/// host's own request waits on its ticket ([`Waiter::ended`]) and is listed
/// nowhere. A ticket that leaves the file leaves the list
/// ([`Self::left`]). So the list holds no more than the file does,
/// whatever a session takes of it.
///
/// The session is told a second list on the same word: the leases of the
/// gateway's requests that an arrival named to be put out
/// ([`Self::name`]).
#[derive(Debug, Default)]
pub(crate) struct Turned {
    tickets: Mutex<BTreeSet<Place>>,
    /// The leases that an arrival named to be put out, in the order they
    /// were named, until the gateway's session takes them
    /// ([`Self::take_named`]): [`NAMED_MOST`] at the most.
    #[cfg(feature = "controller")]
    named: Mutex<Vec<u64>>,
    /// Whether a lease stands named and not taken: written under the lock
    /// of the named leases, and read with no lock by a session's take
    /// ([`Self::take_named`]).
    #[cfg(feature = "controller")]
    any_named: AtomicBool,
    wake: Notify,
}

/// The most leases that wait named for one gateway's session
/// ([`Turned::name`]). A lease named past them is told to nobody: its
/// request runs on, and the arrival waits on its ticket.
#[cfg(feature = "controller")]
const NAMED_MOST: usize = 1_024;

impl Turned {
    /// Lists the ticket of `place`, whose turn came.
    fn list(&self, place: Place) {
        self.tickets.lock().insert(place);
        // A word said while no session waits keeps its permit.
        self.wake.notify_one();
    }

    /// Lists the lease of number `lease`, which an arrival named to be put
    /// out, and says the list's word: whether the list took it. A list
    /// that holds [`NAMED_MOST`] leases takes no more.
    #[cfg(feature = "controller")]
    fn name(&self, lease: u64) -> bool {
        let mut named = self.named.lock();
        let takes = named.len() < NAMED_MOST;
        if takes {
            named.push(lease);
            self.any_named.store(true, Ordering::Release);
            drop(named);
            self.wake.notify_one();
        }
        takes
    }

    /// Takes the leases named so far, in the order they were named. A
    /// session takes them behind the turns ([`Self::take_unless`]), under
    /// the seat's word of that take.
    ///
    /// A session asks at each wake of its list, and most wakes are a
    /// turn's: where no lease stands named the take reads one word and
    /// takes no lock. A lease named behind that read says the list's word
    /// again ([`Self::name`]), so the session's next wake takes it.
    #[cfg(feature = "controller")]
    pub(crate) fn take_named(&self) -> Vec<u64> {
        if !self.any_named.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut named = self.named.lock();
        self.any_named.store(false, Ordering::Release);
        std::mem::take(&mut *named)
    }

    /// Ends where a turn was listed since the last wait ended.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) async fn told(&self) {
        self.wake.notified().await;
    }

    /// Takes the tickets listed so far, in the order their turns came,
    /// unless `handed_on` says that the list is another session's by now:
    /// `None` then, and the list stands.
    ///
    /// The word is asked under the list's lock. A session that starts
    /// takes that lock to list the turns that stand
    /// ([`Tickets::turned_of`]), behind its welcome. So a session that a
    /// newer one replaced takes nothing the newer one listed. What it
    /// took ahead of that listing is listed there again while its turn
    /// stands.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn take_unless(&self, handed_on: impl FnOnce() -> bool) -> Option<Vec<u64>> {
        let mut listed = self.tickets.lock();
        if handed_on() {
            return None;
        }
        let taken = std::mem::take(&mut *listed);
        Some(taken.into_iter().map(|(.., id)| id).collect())
    }

    /// Lists each turn of `standing` that is not listed, in its place
    /// among those that are. It says the list's word where the list holds
    /// a ticket. A session that starts is told so
    /// ([`Tickets::turned_of`]): a turn that stands and is listed no more
    /// was taken by a session before.
    #[cfg(any(test, feature = "controller"))]
    fn also(&self, standing: impl IntoIterator<Item = Place>) {
        let mut listed = self.tickets.lock();
        listed.extend(standing);
        if !listed.is_empty() {
            self.wake.notify_one();
        }
    }

    /// Takes the ticket of `place` off the list: it left the file, and no
    /// session is told its turn.
    fn left(&self, place: Place) {
        self.tickets.lock().remove(&place);
    }

    /// Says the list's word again. A session that a newer one replaced
    /// was woken by it and takes nothing: the newer one tells the list.
    #[cfg(feature = "controller")]
    pub(crate) fn again(&self) {
        self.wake.notify_one();
    }
}

/// Where a ticket on file stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stands {
    /// In its order.
    Waiting,
    /// Its turn came at the instant. Where the turn booked its part, the
    /// number is the room's it booked on ([`Room::number`]): the booking
    /// stands on that room's load limits, and is handed to its request or ended
    /// on that room alone.
    Turned(Instant, Option<u64>),
    /// The close ended it: its host reads so at its wait.
    Closed,
}

/// What a ticket on file still counts of its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Counts {
    /// Its end, as it comes.
    End,
    /// Its end, and a turn's as aged ([`TicketEnd::Aged`]): its turn came
    /// to it starved ([`File::starved`]).
    Aged,
    /// Nothing: its end was counted while it stayed on file, at the close,
    /// or where a later document held it no more. No later end of it
    /// counts.
    Nothing,
    /// Its end, as it comes, and its room is told where its request takes
    /// its turn up with its part booked there ([`Room::took_turn`]): the
    /// ticket of an arrival under entries that may put a request out,
    /// written behind its filing ([`Tickets::sought`]), or where a later
    /// document that keeps the ticket says so ([`Tickets::applied`]). A
    /// turn that comes to it starved writes [`Self::Aged`] in this word's
    /// place, and the room is told nothing of that request.
    Listed,
}

#[derive(Debug)]
struct Ticket {
    admission: Arc<str>,
    model: Arc<str>,
    band: i32,
    part: Part,
    pools: u8,
    /// The gateway whose request holds it ([`Asked::gateway`]).
    gateway: GatewayId,
    stands: Stands,
    /// When it was issued: its wait runs from here.
    issued: Instant,
    /// The number of the document it was issued under ([`Rooms::number`]):
    /// that document's limits charged its request.
    under: u64,
    /// What its end still counts. One byte holds the word, among the
    /// record's other small fields. A field that grows the record grows
    /// every entry of the file's map: where an entry passed a power of
    /// two so, a ticket's leave paid 22 instructions, counted with
    /// Callgrind. A tenant's fingerprint would grow the record too: the
    /// rings keep the tenant of each ticket they hold
    /// ([`tenant_fair::Rings`]).
    counts: Counts,
    /// The count its request stated at its issue ([`Asked::held_blocks`]).
    /// The ask that hands the ticket back reads it
    /// ([`Tickets::held_blocks`]), and it leaves the file with the ticket.
    held_blocks: u16,
    /// The tokens that the limits charged its request as cached, at the
    /// decision that issued it ([`Tickets::charged_cached`]): nothing
    /// where that decision took no estimate. The request's turn reads it
    /// ([`Tickets::turned_charged`]), and it leaves the file with the
    /// ticket.
    charged_cached: u32,
    waiter: Arc<Waiter>,
}

impl Ticket {
    fn turn(&mut self, now: Instant, booked: Option<u64>) {
        self.stands = Stands::Turned(now, booked);
        self.waiter.end(NOW);
    }

    /// The end the ticket counts where it ends by `end`: aged in the place
    /// of a turn's, where its turn came to it starved ([`Counts::Aged`]).
    fn counted_as(&self, end: TicketEnd) -> TicketEnd {
        if self.counts == Counts::Aged && end == TicketEnd::Turn {
            TicketEnd::Aged
        } else {
            end
        }
    }

    /// How long the ticket waited, where its waiting ended at `until`: a
    /// ticket whose turn came waited until that turn.
    fn waited(&self, until: Instant) -> Duration {
        let until = match self.stands {
            Stands::Turned(at, _) => at,
            Stands::Waiting | Stands::Closed => until,
        };
        until.saturating_duration_since(self.issued)
    }

    /// Counts the ticket's `end` on `room`, behind the wait that ended at
    /// `until` ([`Self::waited`]): as it comes, where the ticket counts
    /// its end so ([`Counts::End`]). Any other ticket's is counted out of
    /// line ([`Self::ended_else`]).
    fn ended(&self, room: &(impl Room + ?Sized), end: TicketEnd, until: Instant) {
        if self.counts == Counts::End {
            room.ended(self.band, end, self.waited(until));
        } else {
            self.ended_else(room, end, until);
        }
    }

    /// [`Self::ended`] of a ticket that does not count its end as it
    /// comes. One whose end was counted while it stayed on file counts
    /// none again, and one whose turn came to it starved counts that turn
    /// as aged ([`Self::counted_as`]). One filed under entries that may put
    /// a request out counts its end as it comes ([`Counts::Listed`]).
    ///
    /// Out of line: the end an ask counts for any other ticket stays one
    /// the compiler knows. Read off the ticket there, it cost the take-up
    /// of every turn 26 instructions, counted with Callgrind.
    #[cold]
    #[inline(never)]
    fn ended_else(&self, room: &(impl Room + ?Sized), end: TicketEnd, until: Instant) {
        if self.counts == Counts::Aged {
            room.ended(self.band, self.counted_as(end), self.waited(until));
        } else if self.counts == Counts::Listed {
            room.ended(self.band, end, self.waited(until));
        }
    }

    /// [`Self::ended`] of the turn that the ticket's own request takes up
    /// with its part booked on `room`, behind the wait that ended at
    /// `until`. `seed` is the seed of the ask that takes the turn up. Any
    /// ticket but one that counts its end as it comes is counted out of
    /// line ([`Self::taken_up_else`]).
    fn taken_up(&self, room: &(impl Room + ?Sized), until: Instant, seed: u64) {
        if self.counts == Counts::End {
            room.ended(self.band, TicketEnd::Turn, self.waited(until));
        } else {
            self.taken_up_else(room, until, seed);
        }
    }

    /// [`Self::taken_up`] of a ticket that does not count its end as it
    /// comes ([`Self::ended_else`]). Behind the count, one filed under
    /// entries that may put a request out tells its room of the take-up
    /// ([`Counts::Listed`]), with what the request's listing keeps for a
    /// put-back: the wait that this ticket ended, the count that it kept
    /// of the request's first call, and the document that issued it, whose
    /// limits charged the request. The room is told from here alone: a
    /// turn that its request takes up with nothing booked on the room
    /// tells it nothing, and no arrival would free room by putting that
    /// request out. The ticket of a request that was put back never bears
    /// the word ([`Tickets::applied`]): that request is listed no more.
    #[cold]
    #[inline(never)]
    fn taken_up_else(&self, room: &(impl Room + ?Sized), until: Instant, seed: u64) {
        self.ended_else(room, TicketEnd::Turn, until);
        if self.counts == Counts::Listed {
            let carried = Carried {
                seed,
                waited: self.waited(until),
                held_blocks: self.held_blocks,
                under: Some(self.under),
            };
            room.took_turn(self.part, self.pools, self.band, carried);
        }
    }

    /// The place ticket `id` is listed at for its gateway's session
    /// ([`Turned`]): none while its turn has not come.
    fn place(&self, id: u64) -> Option<Place> {
        match self.stands {
            Stands::Turned(at, _) => Some((at, Reverse(self.band), id)),
            Stands::Waiting | Stands::Closed => None,
        }
    }
}

/// One admission's waiting tickets.
#[derive(Debug, Default)]
struct Held {
    /// How many wait, over every model: what the cap bounds.
    waiting: u32,
    /// Each model's order: the higher band first, then the lower number.
    orders: FxHashMap<Arc<str>, Order>,
}

/// What the entries of an admission's hold say of the next ticket of
/// one band ([`Held::of_entry`]).
#[derive(Clone, Copy, Debug)]
enum OfEntry {
    /// No entry names the band: its ticket reads the admission's words.
    Unnamed,
    /// The band's entry has room: the ticket waits so many milliseconds
    /// at the most, the entry's `queue_timeout_ms`.
    Waits(u32),
    /// The band's entry holds its `queue_size` of waiting tickets.
    Full,
}

impl Held {
    /// What `entries` say of the next ticket of `band`, where `held` is
    /// the waiting tickets of their admission.
    ///
    /// An entry's cap bounds the tickets that wait in its own bands, over
    /// every model. They are counted here, off the orders, and the file
    /// keeps no count of them: an order stands the higher band first, so
    /// an entry's bands are one run of it, and the count ends at the cap.
    /// Where fewer tickets wait over every band, none is counted.
    ///
    /// So the entries of the document that decides count every ticket on
    /// file by its band, whichever document filed it. A later document
    /// whose queues give other entries, or move a band to another one, puts
    /// no ticket out.
    ///
    /// Out of line: a document whose queues give no entry runs none of it.
    #[cold]
    #[inline(never)]
    fn of_entry(held: Option<&Self>, band: i32, entries: &BandEntries) -> OfEntry {
        let Some(own) = entries.of_band(band) else {
            return OfEntry::Unnamed;
        };
        let cap = usize::from(own.queue_size);
        let (lowest, highest) = own.bands;
        let run = (Reverse(highest), u64::MIN)..=(Reverse(lowest), u64::MAX);
        let held = held.filter(|held| held.waiting >= u32::from(own.queue_size));
        let orders = held.into_iter().flat_map(|held| held.orders.values());
        let waiting = orders.flat_map(|order| order.range(run.clone()));
        if waiting.take(cap).count() >= cap {
            OfEntry::Full
        } else {
            OfEntry::Waits(own.queue_timeout_ms)
        }
    }
}

#[derive(Debug, Default)]
struct File {
    /// Set at the close: no ticket is issued behind it.
    closed: bool,
    /// The number of the document the file last heard put in force
    /// ([`Tickets::applied`]), or of its engine's first
    /// ([`Tickets::under`]). An order is woken on its rooms and on no
    /// other, and a call that is lent an earlier document takes no
    /// ticket whose turn came off the file.
    under: u64,
    /// The tickets issued so far: the next one's number, under the word
    /// its request states ([`Asked::minted_under`]).
    issued: u64,
    /// Where the count of a controller's term starts: the draw of the
    /// file's run ([`Tickets::under`]), in the count's lower half. A
    /// controller that runs alone leads the same term behind every start.
    /// Two of its runs that counted from one start would mint the same
    /// numbers, and a request held across the restart would state the
    /// number of another request's ticket. Behind the draw such a number
    /// names no ticket of this file, and its request is a new arrival.
    /// It is no proof: two draws can meet, at odds of the numbers in use
    /// over 2^31. The first 2^31 numbers of a file stand in the order of
    /// their issue: the count wraps behind them at the soonest.
    base: u64,
    /// Every ticket on file, by its number.
    tickets: FxHashMap<u64, Ticket>,
    /// The waiting tickets, by admission.
    held: FxHashMap<Arc<str>, Held>,
    /// The turns a controller's sessions tell, by the gateway that holds
    /// each ticket ([`Turned`]).
    turned: FxHashMap<GatewayId, Arc<Turned>>,
}

impl File {
    /// The first tickets of an order take their turns, one after another,
    /// while each fits the room. Over a pool whose lists stand empty every
    /// ticket's turn comes, with nothing booked: its request is shed with
    /// no endpoint. Between two lists of its host a pool's load limits count no
    /// worker, and a request alone asks the next list. There one ticket's
    /// turn comes with nothing booked, once a pass of the load limits
    /// ([`Room::unlisted`]): its request has the next list asked, and the
    /// others wait. So it is on load limits no request asked yet, where a
    /// ticket waits across a pushed document ([`Tickets::applied`]).
    ///
    /// Under a document whose queues age, the starved tickets
    /// are tried ahead of the order ([`Self::starved`]), where a turn
    /// books its part: a turn with nothing booked is no starved ticket's.
    /// `ages` is that word of the room's entries ([`BandEntries::ages`]).
    /// The caller reads it off the room it holds by its type: read here
    /// it is a call through the room's table at every turn.
    /// Where an entry says an order other than `fifo`
    /// ([`BandEntries::walks`]), that pass goes on: the order's first
    /// tickets take their turns there too, with the tickets that may pass
    /// the first one that does not fit ([`Self::fits_ahead`]). The turns
    /// below then find a first ticket that does not fit, or none.
    ///
    /// Under a document one of whose orders gives its band's every turn,
    /// that pass gives the order's every turn ([`Self::turns_ahead`]) and
    /// answers so: the turns below do not follow it. They go on from band
    /// to band by arrival, and a booking that failed in the pass books in
    /// them where a request ended in between: a lower band would then go
    /// by arrival, past its own order. One test of the pass's answer,
    /// which a turn under entries that age pays: the pass told the room
    /// whether a ticket waits still, and the turn returns.
    ///
    /// Where the order keeps tickets by size, the turns below are given
    /// out of line, and each ticket leaves both orders there
    /// ([`Self::turns_by_size`]): one test a turn, ahead of the loop.
    ///
    /// `lent` is the number of the document that lends `room`. An order
    /// is woken on the rooms of the document the file last heard put in
    /// force, and on no other ([`Self::under`]): a turn booked on an
    /// earlier document's room would book load limits that went.
    fn wake(
        &mut self,
        admission: &str,
        model: &str,
        room: &dyn Room,
        ages: bool,
        lent: u64,
        now: Instant,
    ) {
        if lent != self.under {
            return;
        }
        let Some(held) = self.held.get_mut(admission) else {
            return;
        };
        let Some(order) = held.orders.get_mut(model) else {
            return;
        };
        let unstaffed = room.unstaffed();
        let unlisted = !unstaffed && !order.is_empty() && room.unlisted();
        if ages && !unstaffed && !unlisted && !order.is_empty() {
            let waiting = (&mut *order, &mut held.waiting);
            if Self::starved::<true>(&mut self.tickets, &mut self.turned, waiting, room, now) {
                return;
            }
        }
        // Where the order keeps tickets by size, its own turns are given
        // out of line, and each ticket leaves both orders there
        // ([`Self::turns_by_size`]): one test a turn, ahead of the loop.
        if order.keeps_by_size() {
            let (tickets, told) = (&mut self.tickets, &mut self.turned);
            let waiting = (&mut *order, &mut held.waiting);
            return Self::turns_by_size(tickets, told, waiting, room, (unstaffed, unlisted), now);
        }
        while let Some(&(_, id)) = order.first() {
            let mut turned = false;
            let mut filed = self.tickets.get_mut(&id);
            if let Some(ticket) = filed.as_deref_mut() {
                let free = unstaffed || unlisted;
                let booked = !free && room.book(ticket.part, ticket.pools, ticket.band);
                if !free && !booked {
                    break;
                }
                ticket.turn(now, booked.then(|| room.number()));
                Self::tell(&mut self.turned, ticket, id);
                turned = true;
            }
            // No ticket waits by size here, by the test ahead of the loop.
            order.leave_first_unsized(filed.as_deref());
            held.waiting = held.waiting.saturating_sub(1);
            if unlisted && turned {
                break;
            }
        }
        room.waits(!order.is_empty());
    }

    /// The own turns of an order that keeps tickets by size, out of line:
    /// the turns of [`Self::wake`], whose rows stand here a second time,
    /// and each ticket leaves both orders ([`Order::leave_first`]).
    /// `waiting` is the order, and the count of its admission's waiting
    /// tickets.
    ///
    /// Under a document that says `smallest-first` these are turns with
    /// nothing booked, over a pool whose lists stand empty or between two
    /// lists of its host: every booked turn is given ahead of the order's
    /// own ([`Self::turns_ahead`]), and the order's own do not follow.
    /// Under an earlier document that does not say the word they book by
    /// arrival, as the turn's own loop does: a ticket that a later
    /// document's filing filed by size can wait here ahead of that
    /// document's push ([`Tickets::applied`]).
    ///
    /// A call out of line from the turn's loop that came back into it cost
    /// a turn of every other order seven instructions, counted with
    /// Callgrind. So the turn asks once, ahead of its loop, whether a
    /// ticket waits by size, and its own loop keeps the rows it had.
    #[cold]
    #[inline(never)]
    fn turns_by_size(
        tickets: &mut FxHashMap<u64, Ticket>,
        told: &mut FxHashMap<GatewayId, Arc<Turned>>,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        (unstaffed, unlisted): (bool, bool),
        now: Instant,
    ) {
        let free = unstaffed || unlisted;
        while let Some(&(_, id)) = order.first() {
            let mut turned = false;
            let mut filed = tickets.get_mut(&id);
            if let Some(ticket) = filed.as_deref_mut() {
                let booked = !free && room.book(ticket.part, ticket.pools, ticket.band);
                if !free && !booked {
                    break;
                }
                ticket.turn(now, booked.then(|| room.number()));
                Self::tell(told, ticket, id);
                turned = true;
            }
            order.leave_first(filed.as_deref());
            *waiting = waiting.saturating_sub(1);
            if unlisted && turned {
                break;
            }
        }
        room.waits(!order.is_empty());
    }

    /// Gives the starved tickets of an order their turns, ahead of the
    /// order: what the entries that age say of it
    /// ([`BandEntries::ageing`]). `waiting` is the order, and the count of
    /// its admission's waiting tickets.
    ///
    /// An entry's first ticket in the order is starved once it waited the
    /// entry's `starvation_threshold_ms`, from its issue in this file. The
    /// starved tickets are tried the lowest band's first, each against
    /// the room's whole limit, and one that books takes its turn ahead of
    /// every higher band: the ask that takes that turn up counts it as
    /// aged ([`Counts::Aged`]). The next ticket of its entry may be
    /// starved too, so the pass starts again behind each turn. It ends
    /// where no starved ticket books, and the order goes on without them.
    ///
    /// Only an entry's first ticket is asked its age: one compare an
    /// entry. No timer is kept: a ticket that turns starved between two
    /// events is tried at the upkeep's next pass ([`Tickets::sweep`]).
    ///
    /// `TURN` says that the pass is a turn's ([`Self::wake`]). There,
    /// under a document whose entries say an order other than `fifo`,
    /// each of which walks its band by arrival ([`BandEntries::walks`]),
    /// the pass goes on with the tickets that fit ([`Self::fits_ahead`]):
    /// it holds the entries, and a turn that asked the room for them
    /// would pay a call through its table. Under a document one of whose
    /// orders gives every turn ([`BandEntries::every_turn`]), the turn's
    /// pass ends with the turns of such a document
    /// ([`Self::turns_ahead`]): one test of the entries at its end, which
    /// a turn under entries that age pays. An arrival's pass
    /// ([`Self::starved_ahead`]) does not go on: the arrival files a
    /// ticket, and its order may then choose it.
    ///
    /// It answers whether it gave the order's every turn: behind
    /// [`Self::turns_ahead`] alone. The turn then gives none by arrival
    /// ([`Self::wake`]). It has told the room by then whether a ticket
    /// waits still ([`Room::waits`]), as the turn's last row does, and the
    /// turn returns with nothing more to say.
    ///
    /// The pass's rows stand in this function alone, once for each word
    /// of `TURN`. Laid in line at a third place, the compiler kept one
    /// copy of them out of line, and each pass paid about fifty
    /// instructions for the call, counted with Callgrind.
    ///
    /// Out of line: an order under a document whose entries do not age
    /// runs none of it.
    #[cold]
    #[inline(never)]
    fn starved<const TURN: bool>(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut FxHashMap<GatewayId, Arc<Turned>>,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
    ) -> bool {
        let entries = room.entries();
        if TURN && entries.walks() {
            Self::fits_ahead(tickets, turned, (order, waiting), room, now);
            return false;
        }
        let mut went = true;
        while went {
            went = entries.ageing().any(|entry| {
                let (lowest, highest) = entry.bands;
                // The order stands the higher band first, so its first
                // ticket answers for an entry whose bands hold it, and for
                // one whose bands all lie over it: no ticket of that entry
                // waits. Only under a higher band's ticket is the entry's
                // run of the order searched.
                let first = match order.first().copied() {
                    Some((Reverse(band), _)) if band > highest => {
                        let run = (Reverse(highest), u64::MIN)..=(Reverse(lowest), u64::MAX);
                        order.range(run).next().copied()
                    }
                    first => first.filter(|&(Reverse(band), _)| band >= lowest),
                };
                let Some((band, id)) = first else {
                    return false;
                };
                let Some(ticket) = tickets.get_mut(&id) else {
                    return false;
                };
                let threshold = Duration::from_millis(entry.starvation_threshold_ms.into());
                // One compare of two times, as an order's pass asks its
                // tickets ([`Starved`]): the clock's own subtraction is a
                // call.
                let starved = Starved::of((band.0, now, threshold)).at(ticket.issued);
                // Booked as the highest band: no entry lies over it, so a
                // starved ticket reads each load limit's whole ceiling and
                // takes the room that a reserve keeps from its own band.
                if !starved || !room.book(ticket.part, ticket.pools, i32::MAX) {
                    return false;
                }
                ticket.counts = Counts::Aged;
                ticket.turn(now, Some(room.number()));
                Self::tell(turned, ticket, id);
                order.leave(&(band, id), ticket);
                *waiting = waiting.saturating_sub(1);
                true
            });
        }
        if TURN && entries.every_turn() {
            Self::turns_ahead(tickets, turned, (&mut *order, waiting), room, now);
            room.waits(!order.is_empty());
            return true;
        }
        false
    }

    /// [`Self::starved`] over the order of the arrival `asked`, ahead of
    /// its own booking ([`Tickets::admit`]): a starved ticket that fits
    /// goes ahead of an arriving request too, whatever its band. On the
    /// room of the document in force alone, as an order is woken
    /// ([`Self::wake`]): `lent` is that document's number.
    ///
    /// It answers what the arrival reads of the file behind that pass:
    /// what the entry of its band says of its ticket
    /// ([`Held::of_entry`]), whether the admission's queue stands full at
    /// `cap`, and the order's first ticket. The arrival read them ahead of
    /// the pass. A second read in the arrival's own road takes the file's
    /// two lookups out of line there, and a ticket's issue paid 44
    /// instructions for that, counted with Callgrind.
    #[cold]
    #[inline(never)]
    fn starved_ahead(
        &mut self,
        asked: &Asked<'_>,
        room: &dyn Room,
        (lent, cap): (u64, u16),
        now: Instant,
    ) -> (OfEntry, bool, Option<(Reverse<i32>, u64)>) {
        let entries = room.entries();
        let Some(held) = self.held.get_mut(asked.admission) else {
            return (Held::of_entry(None, asked.band, entries), false, None);
        };
        // One lookup of the order serves the pass and the read behind it.
        let mut first = None;
        if let Some(order) = held.orders.get_mut(asked.model) {
            if lent == self.under {
                let waiting = (&mut *order, &mut held.waiting);
                Self::starved::<false>(&mut self.tickets, &mut self.turned, waiting, room, now);
            }
            first = order.first().copied();
        }
        let full = held.waiting >= u32::from(cap);
        (
            Held::of_entry(Some(&*held), asked.band, entries),
            full,
            first,
        )
    }

    /// Whether the arrival whose ticket `id` the file just filed looks for
    /// a request to put out ([`Tickets::sought`]), under `entries`: its
    /// part, the pools it books and its band where it does. `listed` and
    /// `looks` are its room's two words of it ([`Room::sought`]). Under
    /// `listed` the ticket counts its end from here on as one that tells
    /// its room of its turn's take-up ([`Counts::Listed`]).
    ///
    /// Under `looks` the arrival looks where its ticket still waits and
    /// stands first in its order: no ticket of its band or of a higher one
    /// waits ahead of it. And no starved ticket waits in that order: the
    /// first ticket of an entry that ages waited that entry's
    /// `starvation_threshold_ms` ([`Self::starved`]). Room that opens goes
    /// to that ticket first, whatever the arrival's band, so an arrival
    /// puts nobody out behind it.
    ///
    /// The file's two maps of orders are read here by the calls that a
    /// turn's pass reads them by. The ask is the one caller of their shared
    /// reads, and holds them in line: a second caller here would take them
    /// out of it, for every ticket of every document.
    ///
    /// Out of line and cold: only an arrival that may put a request out
    /// asks it.
    #[cold]
    #[inline(never)]
    fn seeks(
        &mut self,
        id: u64,
        (listed, looks): (bool, bool),
        entries: &BandEntries,
        now: Instant,
    ) -> Option<(Part, u8, i32)> {
        let ticket = self.tickets.get_mut(&id)?;
        if listed && ticket.counts == Counts::End {
            ticket.counts = Counts::Listed;
        }
        if !looks {
            return None;
        }
        let ticket = self.tickets.get(&id)?;
        if ticket.stands != Stands::Waiting {
            return None;
        }
        let held = self.held.get_mut(&*ticket.admission)?;
        let order = held.orders.get_mut(&*ticket.model)?;
        if order.first() != Some(&(Reverse(ticket.band), id)) {
            return None;
        }
        let starved = entries.ageing().any(|entry| {
            let (lowest, highest) = entry.bands;
            let run = (Reverse(highest), u64::MIN)..=(Reverse(lowest), u64::MAX);
            let first = order.range(run).next();
            let first = first.and_then(|(_, id)| self.tickets.get(id));
            let threshold = Duration::from_millis(entry.starvation_threshold_ms.into());
            let starved = Starved::of((highest, now, threshold));
            first.is_some_and(|first| starved.at(first.issued))
        });
        (!starved).then_some((ticket.part, ticket.pools, ticket.band))
    }

    /// What goes ahead of an order's own turns under a document whose
    /// entries say an order other than `fifo`, each of which walks its
    /// band by arrival ([`BandEntries::walks`]): the starved tickets
    /// ([`Self::starved`]), then the order's first tickets, each while it
    /// fits, and where one does not fit the tickets that its band's order
    /// lets pass it ([`Self::chosen`]). `waiting` is the order, and the
    /// count of its admission's waiting tickets.
    ///
    /// The first tickets take their turns here, ahead of the pass, and
    /// not in the turns that follow this call: a ticket that passes books
    /// room, and a ticket ahead of it that fits is owed that room first.
    /// So bands stay strict, and the pass is the band's where the order
    /// stops. An entry that says such an order ages: the validator refuses
    /// one that states no threshold.
    ///
    /// An order of one ticket runs no pass: there is nothing to choose
    /// among, and the turns that follow this call try that ticket by
    /// arrival ([`Self::wake`]).
    ///
    /// Out of line: a document whose entries all say `fifo` runs none of
    /// it.
    #[cold]
    #[inline(never)]
    fn fits_ahead(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut FxHashMap<GatewayId, Arc<Turned>>,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
    ) {
        Self::starved::<false>(tickets, turned, (&mut *order, &mut *waiting), room, now);
        while let Some(&(_, id)) = order.first() {
            let Some(ticket) = tickets.get_mut(&id) else {
                break;
            };
            if !room.book(ticket.part, ticket.pools, ticket.band) {
                break;
            }
            ticket.turn(now, Some(room.number()));
            Self::tell(turned, ticket, id);
            order.leave_first(Some(ticket));
            *waiting = waiting.saturating_sub(1);
        }
        // An order of one ticket has nothing to choose among: a pass
        // could give that ticket alone, and the turns that follow this
        // call try it by arrival.
        if order.len() > 1 {
            Self::chosen(tickets, turned, (order, waiting), room, now);
        }
    }

    /// Every turn of an order under a document one of whose orders gives
    /// every turn of its bands ([`BandEntries::every_turn`]), behind the
    /// starved tickets ([`Self::starved`]). `waiting` is the order, and
    /// the count of its admission's waiting tickets.
    ///
    /// A band whose order gives its every turn ([`BandTerms::every_turn`])
    /// gives its earliest ticket none by arrival ahead of its pass: the
    /// pass goes first, once, and chooses among the band's tickets
    /// ([`Self::chosen`]). Behind it the band's earliest tickets take
    /// their turns by arrival, each while it fits. Where one does not
    /// fit, no lower band goes. A band of any other order takes its turns
    /// as under [`Self::fits_ahead`]: its first tickets while each fits,
    /// then its pass.
    ///
    /// An order of one ticket runs no such pass: that ticket goes by
    /// arrival, as the pass would give it. `tenant-fair` keeps its pass
    /// there, whose rings hear a turn from the pass alone. Nor does an
    /// order of one ticket run the pass of a band of another order,
    /// behind that band's first turns.
    ///
    /// The ticket of a request that was put back goes ahead of its band's
    /// pass, by arrival ([`put_back`]): while one leads the order the band
    /// is not counted as passed, so its pass follows that ticket's turn in
    /// the same call. Where that ticket does not fit, nobody of its band
    /// goes.
    ///
    /// The turns by arrival are given here, each band's behind its pass,
    /// and the order's own turns do not follow ([`Self::wake`]): those go
    /// on from band to band by arrival. Behind a booking that failed here
    /// they tried it again, and where a request ended in between they
    /// went on into the lower band ahead of its pass.
    ///
    /// Out of line: a document none of whose orders gives every turn runs
    /// none of it.
    #[cold]
    #[inline(never)]
    fn turns_ahead(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut FxHashMap<GatewayId, Arc<Turned>>,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
    ) {
        let entries = room.entries();
        // The band whose pass went: it goes once a band.
        let mut passed = None;
        while let Some(&(Reverse(band), id)) = order.first() {
            let by = entries.order_of(band).0;
            let every = BandTerms::every_turn(by);
            if every && passed != Some(band) && !put_back(id) {
                passed = Some(band);
                // An order of one ticket has nothing to choose among: its
                // ticket goes by arrival below, as the pass would give it.
                // The rings of `tenant-fair` hear a turn from the pass
                // alone, so that order keeps its pass.
                if order.len() > 1 || by == QueueOrder::TenantFair {
                    Self::chosen(tickets, turned, (&mut *order, &mut *waiting), room, now);
                    // The pass may have given the first ticket its turn.
                    continue;
                }
            }
            let Some(ticket) = tickets.get_mut(&id) else {
                // No record: the key leaves, as in the order's own turns.
                order.leave_first(None);
                *waiting = waiting.saturating_sub(1);
                continue;
            };
            if !room.book(ticket.part, ticket.pools, ticket.band) {
                if every {
                    return;
                }
                break;
            }
            ticket.turn(now, Some(room.number()));
            Self::tell(turned, ticket, id);
            order.leave_first(Some(ticket));
            *waiting = waiting.saturating_sub(1);
        }
        // Behind the turns the order is empty, or a band of another order
        // stopped at its first ticket: its pass is owed, as under
        // `fits_ahead`, and an order of one ticket has nothing to choose
        // among there either.
        if order.len() > 1 {
            Self::chosen(tickets, turned, (order, waiting), room, now);
        }
    }

    /// Gives the tickets that a band's order chooses their turns: the
    /// band is the order's first ticket's, and its entry says an order
    /// other than `fifo` ([`BandEntries::order_of`]). `waiting` is the
    /// order, and the count of its admission's waiting tickets.
    ///
    /// One arm an order, which names the type that answers for it
    /// ([`Chooses`]). Bands stay strict: only the band of the order's
    /// first ticket is read, and where none of its tickets goes, no lower
    /// band goes.
    ///
    /// The filing of a ticket runs the same pass, where the new ticket's
    /// part would fit ([`Self::fits_behind`]).
    ///
    /// No pass runs while the order's first ticket is one of a request
    /// that was put back ([`put_back`]): nobody of its band passes that
    /// ticket, under any order, and the band goes by arrival until its
    /// turn came. The ticket's number says so from the instant it is
    /// filed, so no pass meets it as any other ticket.
    ///
    /// Out of line: a document whose entries all say `fifo` runs none of
    /// it.
    #[cold]
    #[inline(never)]
    fn chosen(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut FxHashMap<GatewayId, Arc<Turned>>,
        waiting: (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
    ) {
        let Some(&(Reverse(band), id)) = waiting.0.first() else {
            return;
        };
        if put_back(id) {
            return;
        }
        let (by, threshold) = room.entries().order_of(band);
        let asks = (band, now, Duration::from_millis(threshold.into()));
        match by {
            QueueOrder::FirstFit => Self::pass::<FirstFit>(tickets, turned, waiting, room, asks),
            QueueOrder::BestFit => Self::pass::<BestFit>(tickets, turned, waiting, room, asks),
            // No pass: the band's first ticket goes first, and alone.
            QueueOrder::Fifo => {}
            // The smallest ticket that fits goes, by the band's second order.
            QueueOrder::SmallestFirst => {
                Self::pass_by_size(tickets, turned, waiting, room, asks);
            }
            // The band's tenants take turns in a ring.
            QueueOrder::TenantFair => {
                Self::pass::<TenantFair>(tickets, turned, waiting, room, asks);
            }
        }
    }

    /// The pass of `smallest-first` ([`SmallestFirst`]), for its arm of
    /// [`Self::chosen`].
    ///
    /// It runs where the band's earliest ticket waits by size
    /// ([`Order::first_by_size`]). No ticket behind such a ticket waited
    /// longer, so its age answers for the band, and the pass asks it
    /// alone. A ticket that stands ahead of one that waited longer is not
    /// filed by size ([`Self::files_by_size`]): while it stands first no
    /// pass by size runs, and the band goes by arrival. So nobody passes
    /// a starved ticket that stands behind a younger one.
    ///
    /// Out of line: the pass keeps the numbers of its band's reach, and in
    /// line they stood in the frame that every order's pass shares.
    #[inline(never)]
    fn pass_by_size(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut FxHashMap<GatewayId, Arc<Turned>>,
        waiting: (&mut Order, &mut u32),
        room: &dyn Room,
        asks: Asks,
    ) {
        if !waiting.0.first_by_size(tickets) {
            return;
        }
        Self::pass::<SmallestFirst>(tickets, turned, waiting, room, asks);
    }

    /// One pass of the order `C` over the band of `asks`, which is the
    /// band of the order's first ticket. `waiting` is the order, and the
    /// count of its admission's waiting tickets.
    ///
    /// The pass asks `C` for the band's next ticket, one look after
    /// another ([`Chooses::next`]), and books the part of each one it is
    /// given. The booking judges again: a look whose room went to another
    /// request books nothing, and the pass goes on. A ticket that books
    /// takes its turn and leaves the order by its key, as any turn does.
    /// The order hears what became of each ticket it gave
    /// ([`Chooses::went`]).
    ///
    /// Nobody passes a starved ticket. Under an order that gives its
    /// band's every turn, the band's earliest ticket is asked its age
    /// here, once a pass: one that waited its entry's
    /// `starvation_threshold_ms` ends the pass, and the band is `fifo`
    /// until none is starved. That test subtracts two clock times, a
    /// call, where every other age test compares two ([`Starved`]): in
    /// line here, the compare moved the compiler's lay of the pass, and
    /// a full reach under `best-fit` read 80 instructions more in it,
    /// counted with Callgrind.
    ///
    /// In line in its one caller: an order's pass is that order's own
    /// rows, as if it stood there.
    #[inline(always)]
    fn pass<C: Chooses>(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut FxHashMap<GatewayId, Arc<Turned>>,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        asks: Asks,
    ) {
        let (band, now, threshold) = asks;
        if C::EVERY_TURN {
            let first = order.first().and_then(|at| tickets.get(&at.1));
            let starved = |first: &Ticket| now.saturating_duration_since(first.issued) >= threshold;
            if first.is_some_and(starved) {
                return;
            }
        }
        let mut by = C::start(order, band);
        loop {
            let (at, ticket) = match by.next(order, tickets, room, asks) {
                Look::Take(at, ticket) => (at, ticket),
                Look::Past => continue,
                Look::Gone(at) => {
                    order.gone(&at);
                    continue;
                }
                Look::End => break,
            };
            let booked = room.book(ticket.part, ticket.pools, band);
            if booked {
                ticket.turn(now, Some(room.number()));
                Self::tell(turned, ticket, at.1);
                order.leave(&at, ticket);
                *waiting = waiting.saturating_sub(1);
            }
            by.went(order, at, booked);
        }
    }

    /// What follows a filing under a document one of whose entries says
    /// `tenant-fair` or `smallest-first` ([`BandEntries::own_filing`]):
    /// the ticket `id` that `asked` just filed joins its tenant's line in
    /// its order's rings ([`Order::join_line`]), where its own band's
    /// entry says `tenant-fair`. Where that entry says `smallest-first`,
    /// it is filed by its size ([`Self::files_by_size`]). Then the
    /// filing's pass runs ([`Self::fits_behind`]). All under the filing's
    /// own hold of the file's lock ([`Tickets::admit`]): the ticket waits
    /// still, and no pass runs between its filing and its line. A ticket
    /// of a band whose entry says another order joins none.
    ///
    /// Out of line, and beside the filing's pass, not ahead of it: a
    /// filing under any other document calls [`Self::fits_behind`] as if
    /// this stood nowhere. A second call ahead of that one, handed the
    /// entries, cost [`Tickets::admit`] seven instructions over two
    /// filings and a turn taken up, under a document whose entries all
    /// say `fifo`, counted with Callgrind.
    ///
    /// Under entries that may put a placed request out, the filing's rows
    /// call it for every order but `fifo` ([`Tickets::sought_behind`]):
    /// the test of the band's own entry stands here.
    #[cold]
    #[inline(never)]
    fn lines_up(&mut self, id: u64, asked: &Asked<'_>, room: &dyn Room, lent: u64, now: Instant) {
        let by = room.entries().order_of(asked.band).0;
        if by == QueueOrder::TenantFair {
            let held = self.held.get_mut(asked.admission);
            if let Some(order) = held.and_then(|held| held.orders.get_mut(asked.model)) {
                order.join_line(&(Reverse(asked.band), id), asked.tenant);
            }
        } else if by == QueueOrder::SmallestFirst {
            self.files_by_size(id, asked, now);
        }
        self.fits_behind(asked, room, lent, now);
    }

    /// [`Self::chosen`] over the order that the ticket of `asked` just
    /// joined, behind its filing and under the filing's own hold of the
    /// file's lock ([`Tickets::admit`]). An arrival passes no waiting
    /// ticket of its band, so it takes a ticket, and its order may then
    /// choose it. The pass gives the earliest tickets that fit their turns:
    /// the new one among them, where it stands inside its band's reach and
    /// behind no starved one. Its request reads the ticket, and then that
    /// turn.
    ///
    /// A look at the new part comes first: a ticket that would not fit
    /// asks no pass. On the room of the document in force alone, as an
    /// order is woken ([`Self::wake`]): `lent` is the number of the
    /// document that lends `room`.
    #[cold]
    #[inline(never)]
    fn fits_behind(&mut self, asked: &Asked<'_>, room: &dyn Room, lent: u64, now: Instant) {
        if lent != self.under || !room.candidate(asked.part, asked.pools, asked.band) {
            return;
        }
        let Some(held) = self.held.get_mut(asked.admission) else {
            return;
        };
        let Some(order) = held.orders.get_mut(asked.model) else {
            return;
        };
        let waiting = (&mut *order, &mut held.waiting);
        Self::chosen(&mut self.tickets, &mut self.turned, waiting, room, now);
        room.waits(!order.is_empty());
    }

    /// Files the ticket of number `id` that `asked` just filed by its
    /// size, for its filing under `smallest-first` ([`Self::lines_up`]):
    /// one insert into its model's second order ([`Order::sized`]), under
    /// the hold of its filing. The pass reads it there.
    ///
    /// One ticket is not filed by size: one that joins ahead of a ticket
    /// of its band ([`Order::any_behind`]). An older leader's number comes
    /// back so ([`of_an_older_term`]), and so does a number that this file
    /// mints past the wrap of its term's count ([`File::base`]). Its wait
    /// in this file starts here, so the ticket behind it waited longer,
    /// and the band's earliest ticket would answer for no age but its
    /// own. It waits in the order of arrival alone, and the band goes by
    /// arrival while it stands first ([`Self::pass_by_size`]).
    ///
    /// The new ticket's wait counts from no earlier than the issue of the
    /// ticket just ahead of it in its band ([`Order::ahead_of`]). Two
    /// requests that file at once read their clocks ahead of the file's
    /// lock, so the later number may bear the earlier instant: its issue
    /// is raised to the other's. Number and issue then agree along the
    /// band, and no ticket behind one that is filed by size waited longer.
    /// Two searches and one lookup a filing, and a second lookup where the
    /// issue is raised. A ticket's deadline does not read its issue, and
    /// stands. Its age and the wait that its end counts read the raised
    /// issue ([`Ticket::waited`]): an instant that a request filed ahead
    /// of it read, so no later than its own filing.
    ///
    /// A call of its own, out of line: the filing of a ticket under
    /// `tenant-fair` runs none of this body.
    #[inline(never)]
    fn files_by_size(&mut self, id: u64, asked: &Asked<'_>, now: Instant) {
        let held = self.held.get_mut(asked.admission);
        let Some(order) = held.and_then(|held| held.orders.get_mut(asked.model)) else {
            return;
        };
        let key = (Reverse(asked.band), id);
        if !order.any_behind(&key) {
            order.sized(key, asked.part);
        }
        // The new ticket's issue is `now`, its filing's: only a later
        // issue just ahead of it looks its record up.
        let ahead = order.ahead_of(&key).and_then(|at| self.tickets.get(&at.1));
        if let Some(later) = ahead.map(|ticket| ticket.issued).filter(|&at| at > now) {
            if let Some(ticket) = self.tickets.get_mut(&id) {
                ticket.issued = later;
            }
        }
    }

    /// Raises the issue of the ticket of number `id`, which `asked` just
    /// filed under a later document ahead of that document's push
    /// ([`Tickets::admit`]): to the issue of the ticket just ahead of it
    /// in its band, where that is later than `now`, its filing's, and the
    /// order keeps tickets by size.
    ///
    /// Such a request files under its own entries. Where they do not say
    /// `smallest-first`, no filing by size raises its ticket's issue
    /// ([`Self::files_by_size`]), and until the push a pass by size on the
    /// rooms in force asks the band's earliest ticket for every age behind
    /// it ([`Self::pass`]). This is that filing's raise, for a ticket that
    /// is not filed by size: no ticket behind one that waits by size
    /// waited longer, across a push too. Its deadline does not read its
    /// issue, and stands.
    ///
    /// Out of line and cold: a request of the document in force runs none
    /// of it. It looks the order up as a filing by size does, by the
    /// lookups that change it: a second call of the lookups that
    /// [`Tickets::admit`] makes took those out of line there, and every
    /// filing paid 46 instructions for it, counted with Callgrind.
    #[cold]
    #[inline(never)]
    fn files_behind(&mut self, id: u64, asked: &Asked<'_>, now: Instant) {
        let held = self.held.get_mut(asked.admission);
        let order = held.and_then(|held| held.orders.get_mut(asked.model));
        let Some(order) = order.filter(|order| order.keeps_by_size()) else {
            return;
        };
        let ahead = order.ahead_of(&(Reverse(asked.band), id));
        let ahead = ahead.and_then(|at| self.tickets.get(&at.1));
        if let Some(later) = ahead.map(|ticket| ticket.issued).filter(|&at| at > now) {
            if let Some(ticket) = self.tickets.get_mut(&id) {
                ticket.issued = later;
            }
        }
    }

    /// Files by size the tickets on file of every band whose entry says
    /// `smallest-first` under the document that lends `rooms`, which was
    /// just put in force ([`Tickets::applied`]): a ticket that was filed
    /// under another order is read by its size from here, and a band that
    /// left the word keeps none by size ([`Order::sized_again`]). A ticket
    /// that stands ahead of one that waited longer is not filed by size,
    /// by each record's own issue: a ticket that was filed under another
    /// order bears its request's own clock, which no filing raised
    /// ([`Self::files_by_size`]).
    ///
    /// A push that brings the word to a band closes here. Ahead of this
    /// call a request that the later document lends is filed by size, its
    /// issue raised ([`Self::files_by_size`]), and one that the document
    /// in force lends files behind it on its own clock. No pass by size
    /// runs over that band until this call: an order is woken on the
    /// rooms in force alone, and under a document that does not say the
    /// word its turns go by arrival ([`Self::turns_by_size`]). A ticket
    /// filed in that window is filed again here by its record's issue,
    /// like any other.
    ///
    /// Out of line: a file whose orders hold no ticket by size, under a
    /// document that does not say the word, reads each order's room and
    /// goes on.
    #[cold]
    #[inline(never)]
    fn sized_again(&mut self, rooms: &impl Rooms) {
        // On the document in force alone, as the orders are woken.
        if rooms.number() != self.under {
            return;
        }
        for (admission, model, pools) in self.orders() {
            let room = rooms.room(&admission, &model, pools);
            let entries = room.as_ref().map(Room::entries);
            let held = self.held.get_mut(&*admission);
            let Some(order) = held.and_then(|held| held.orders.get_mut(&*model)) else {
                continue;
            };
            // The word itself, of an entry that ages as every entry that
            // says it does: a document that says `best-fit` or
            // `tenant-fair` and not this word reads no order again.
            let says = entries.is_some_and(|entries| {
                let by_size = |entry: &BandTerms| entry.queue_order == QueueOrder::SmallestFirst;
                entries.ageing().any(by_size)
            });
            if !says && !order.keeps_by_size() {
                continue;
            }
            let by_size = |band| {
                entries.is_some_and(|entries| entries.order_of(band).0 == QueueOrder::SmallestFirst)
            };
            let tickets = &self.tickets;
            let record = |id| tickets.get(&id).map(|ticket| (ticket.part, ticket.issued));
            order.sized_again(by_size, record);
        }
    }

    /// Lists `ticket`, of number `id`, whose turn came, for the session of
    /// the gateway that holds it. A host's own ticket is listed nowhere.
    // In line at each caller: with a second one it went out of line, and
    // every ticket's turn paid for the call, counted with Callgrind.
    #[inline(always)]
    fn tell(turned: &mut FxHashMap<GatewayId, Arc<Turned>>, ticket: &Ticket, id: u64) {
        if ticket.gateway != GatewayId::LOCAL {
            if let Some(place) = ticket.place(id) {
                turned.entry(ticket.gateway).or_default().list(place);
            }
        }
    }

    /// Lists the lease of number `lease`, which an arrival's ask named to
    /// be put out, for the session of `gateway`, which holds it
    /// ([`Turned::name`]): whether a list took the name. The arrival named
    /// it with this file's lock let go, behind the filing of its own
    /// ticket ([`Tickets::sought`]): the file is taken again for this list
    /// alone.
    ///
    /// A gateway whose session never took its list has none here: its
    /// lease is told to nobody. That is a gateway on a session older than
    /// the first that takes tickets, and a build of that age reads no such
    /// word. A list that is full takes no name either. No frame carries
    /// such a name ([`Tries::untold`]).
    ///
    /// Out of line and cold: only an arrival that named a lease calls it.
    #[cfg(feature = "controller")]
    #[cold]
    #[inline(never)]
    fn name_out(&self, gateway: GatewayId, lease: u64) -> bool {
        let turned = self.turned.get(&gateway);
        turned.is_some_and(|turned| turned.name(lease))
    }

    /// Takes a ticket off the file, and out of its order where it waits.
    /// One whose turn came leaves its gateway's list too
    /// ([`Turned::left`]): no session is told the turn of a ticket that
    /// is gone, and a list that no session takes holds no more than the
    /// file does.
    ///
    /// It answers the ticket, and whether it waited and left its order
    /// with no ticket: such an order takes no turn behind it
    /// ([`Self::left`]).
    fn leave(&mut self, id: u64) -> Option<(Ticket, bool)> {
        let ticket = self.tickets.remove(&id)?;
        let mut emptied = false;
        if ticket.stands == Stands::Waiting {
            if let Some(held) = self.held.get_mut(&*ticket.admission) {
                if let Some(order) = held.orders.get_mut(&*ticket.model) {
                    order.leave(&(Reverse(ticket.band), id), &ticket);
                    emptied = order.is_empty();
                }
                held.waiting = held.waiting.saturating_sub(1);
            }
        } else if let Some(place) = ticket.place(id) {
            if let Some(turned) = self.turned.get(&ticket.gateway) {
                turned.left(place);
            }
        }
        Some((ticket, emptied))
    }

    /// Behind a ticket that left: its `end` is counted, with the instant
    /// its waiting ended ([`Ticket::ended`]), its turn's booking ends
    /// where it stands on the room at hand ([`Stands::Turned`]), and the
    /// order it stood in is woken, on the room in force. A turn booked on
    /// the room of an earlier document ends nothing here: those load limits
    /// went.
    ///
    /// A call may be lent a later document than the file has heard put
    /// in force ([`Tickets::applied`]). Where that document holds the
    /// ticket no more, no room counts its end: its admission's name
    /// does ([`Rooms::unheld`]), as the end it was, and a starved turn's
    /// as aged ([`Ticket::counted_as`]). The push's own pass finds the
    /// ticket on file no more.
    ///
    /// `emptied` says that the ticket waited and left its order with no
    /// ticket ([`Self::leave`]). No turn follows then: the room hears that
    /// none waits, as a turn's last row tells it, on the document in force
    /// alone ([`Self::wake`]). A turn over an order that holds no ticket
    /// did that and nothing else, behind two lookups of the order.
    fn left(
        &mut self,
        ticket: &Ticket,
        emptied: bool,
        (end, until): (TicketEnd, Instant),
        rooms: &impl Rooms,
        now: Instant,
    ) {
        let Some(room) = rooms.room(&ticket.admission, &ticket.model, ticket.pools) else {
            if ticket.counts != Counts::Nothing {
                let (end, waited) = (ticket.counted_as(end), ticket.waited(until));
                rooms.unheld(&ticket.admission, ticket.band, end, waited);
            }
            return;
        };
        ticket.ended(&room, end, until);
        if matches!(ticket.stands, Stands::Turned(_, Some(on)) if on == room.number()) {
            room.unbook(ticket.part, ticket.pools);
        }
        if emptied {
            if rooms.number() == self.under {
                room.waits(false);
            }
            return;
        }
        let ages = room.entries().ages();
        self.wake(
            &ticket.admission,
            &ticket.model,
            &room,
            ages,
            rooms.number(),
            now,
        );
    }

    /// The numbers of the tickets that `gateway` holds, whatever their
    /// state.
    #[cfg(any(test, feature = "controller"))]
    fn held_by(&self, gateway: GatewayId) -> Vec<u64> {
        let theirs = |(&id, ticket): (&u64, &Ticket)| (ticket.gateway == gateway).then_some(id);
        self.tickets.iter().filter_map(theirs).collect()
    }

    /// Takes each ticket of `gone` off the file as its host's give-up
    /// ([`TicketEnd::Client`]): nobody waits on it more. A turn that stood
    /// booked ends its booking, and each order a ticket left is woken.
    #[cfg(any(test, feature = "controller"))]
    fn leave_as_given_up(&mut self, gone: Vec<u64>, rooms: &impl Rooms, now: Instant) {
        for id in gone {
            if let Some((ticket, emptied)) = self.leave(id) {
                self.left(&ticket, emptied, (TicketEnd::Client, now), rooms, now);
            }
        }
    }

    /// The orders that hold a ticket, by their two names and the pools
    /// their first ticket books: a model's requests are of one plan.
    fn orders(&self) -> Vec<(Arc<str>, Arc<str>, u8)> {
        let mut named = Vec::new();
        for (admission, held) in &self.held {
            for (model, order) in &held.orders {
                let first = order.first().and_then(|(_, id)| self.tickets.get(id));
                if let Some(first) = first {
                    named.push((Arc::clone(admission), Arc::clone(model), first.pools));
                }
            }
        }
        named
    }

    /// Wakes every order that holds a ticket, on the room in force.
    fn wake_all(&mut self, rooms: &impl Rooms, now: Instant) {
        let lent = rooms.number();
        if lent != self.under {
            return;
        }
        for (admission, model, pools) in self.orders() {
            if let Some(room) = rooms.room(&admission, &model, pools) {
                let ages = room.entries().ages();
                self.wake(&admission, &model, &room, ages, lent, now);
            }
        }
    }

    /// Hands on each room that a request put out left owed to its order
    /// ([`Room::owing`]): the upkeep's part of [`Tickets::handed`]. No
    /// ticket took such a room at the end of the request's placement: the
    /// first one's part did not fit there. Here each order that holds a
    /// ticket is woken once for each room owed to it, over the one booking
    /// that passes a crossed load limit ([`Handed`]). A room that no ticket
    /// takes is owed on to the next pass, and the pass leaves that order.
    ///
    /// Out of line: only the upkeep calls it, once a second.
    #[cold]
    #[inline(never)]
    fn hand_owed(&mut self, rooms: &impl Rooms, now: Instant) {
        let lent = rooms.number();
        if lent != self.under {
            return;
        }
        for (admission, model, pools) in self.orders() {
            let Some(room) = rooms.room(&admission, &model, pools) else {
                continue;
            };
            while let Some(owing) = room.owing() {
                let handed = Handed {
                    room: owing,
                    left: Cell::new(true),
                };
                let ages = owing.hold().entries.ages();
                self.wake(&admission, &model, &handed, ages, lent, now);
                if handed.left.get() {
                    if let Some(list) = owing.put_out_list() {
                        list.owe();
                    }
                    break;
                }
            }
        }
    }
}

/// What a controller's engine counts of the leases it named to be put out
/// ([`Turned::name`]), for its own log and for nothing else: no series and
/// no field of a snapshot reads the counts.
///
/// - **Sent**: the frames that left, one a lease, counted where a session
///   wrote them.
/// - **Put out**: the named leases that ended as a host gives a request up
///   ahead of its first byte.
/// - **Lost**: the named leases that ended any other way. Mostly a byte
///   went first, and nobody was put out. A gateway may refuse a request
///   just as its worker's answer ends: that request was put out, and its
///   lease counts here.
/// - **Untold**: the names that no frame carried. The gateway's session
///   took no list, or its list was full ([`NAMED_MOST`]). Such a lease
///   counts as lost at its end too, as one told too late does.
///
/// A lease that was named and has not ended counts in neither of the
/// second and the third yet.
#[cfg(feature = "controller")]
#[derive(Debug, Default)]
pub(super) struct Tries {
    sent: AtomicU64,
    put_out: AtomicU64,
    lost: AtomicU64,
    untold: AtomicU64,
    /// The four as the log's last line said them, and when it did.
    said: Mutex<([u64; 4], Option<Instant>)>,
}

/// The least time between two lines that the log is written of those
/// counts at the upkeep's passes ([`Tries::say`]).
#[cfg(feature = "controller")]
const TRIES_SAID_EVERY: Duration = Duration::from_secs(60);

#[cfg(feature = "controller")]
impl Tries {
    /// `frames` frames left, each naming one lease.
    fn sent(&self, frames: u64) {
        self.sent.fetch_add(frames, Ordering::Relaxed);
    }

    /// A named lease ended as given up ahead of its first byte: its request
    /// was put out.
    pub(super) fn put_out(&self) {
        self.put_out.fetch_add(1, Ordering::Relaxed);
    }

    /// A named lease ended any other way: the try is lost.
    pub(super) fn lost(&self) {
        self.lost.fetch_add(1, Ordering::Relaxed);
    }

    /// A lease was named and no list took the name: no frame carries it.
    fn untold(&self) {
        self.untold.fetch_add(1, Ordering::Relaxed);
    }

    /// The four counts: sent, put out, lost, untold.
    fn read(&self) -> [u64; 4] {
        let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
        [&self.sent, &self.put_out, &self.lost, &self.untold].map(read)
    }

    /// Writes the counts to the log in one line, where one of them moved
    /// since the last line. At a pass of the upkeep, `now`, a line is
    /// written a minute behind the last one at the soonest. With no
    /// instant the line is written at once: the close says where the
    /// counts ended. An engine that named no lease takes no lock here.
    fn say(&self, now: Option<Instant>) {
        let counts = self.read();
        if counts == [0; 4] {
            return;
        }
        let mut said = self.said.lock();
        let (told, at) = *said;
        let soon = |now: Instant, at: Instant| now.saturating_duration_since(at) < TRIES_SAID_EVERY;
        if told == counts || now.zip(at).is_some_and(|(now, at)| soon(now, at)) {
            return;
        }
        *said = (counts, now.or(at));
        drop(said);
        let [sent, put_out, lost, untold] = counts;
        info!(sent, put_out, lost, untold, "requests named to be put out");
    }
}

/// The engine's file of tickets.
#[derive(Debug, Default)]
pub(crate) struct Tickets {
    file: Mutex<File>,
    /// The tickets a controller issued this host's requests.
    #[cfg(feature = "follower")]
    asked: asked::AskedTickets,
    /// What a controller's engine counts of the leases it named.
    #[cfg(feature = "controller")]
    pub(super) tries: Tries,
}

impl Tickets {
    /// A file that holds no ticket, under the document that lends
    /// `rooms`: its engine's first ([`File::under`]). It draws where its
    /// count of a controller's term starts ([`File::base`]), as a run
    /// draws where its count of lives starts
    /// ([`membership::base`]).
    pub(crate) fn under(rooms: &impl Rooms) -> Self {
        let file = File {
            under: rooms.number(),
            base: membership::base() & (COUNT >> 1),
            ..File::default()
        };
        Self {
            file: Mutex::new(file),
            #[cfg(feature = "follower")]
            asked: asked::AskedTickets::default(),
            #[cfg(feature = "controller")]
            tries: Tries::default(),
        }
    }

    /// A request of a held band that the open gate did not pass: whether
    /// the profile decides it, it takes a ticket, or it is refused. `room`
    /// is the request's own, and `rooms` lend the room of a ticket that
    /// is another request's.
    ///
    /// A request that states a ticket is answered by it where the ticket
    /// is its own: one its gateway holds, of the request's model and
    /// pools. Where its turn stands the request is not held again,
    /// whichever admission the document in force names for it.
    ///
    /// Such a request passes on the turn's booking where that stands on
    /// its own room, and is handed the part the turn booked, the one its
    /// ticket was issued for. Where a later document names another
    /// admission for it, or its turn booked load limits that went, the booking
    /// ends on the ticket's own room and the request passes with nothing
    /// booked.
    ///
    /// Where the ticket still waits under the request's admission, the
    /// request is answered that ticket again, with the wait it has left.
    /// A gateway asks so of its controller, behind a refusal's retry time
    /// and where a session stands again.
    ///
    /// A ticket of another model or pools is no word of its request, and
    /// neither is one that waits under another admission. It leaves the
    /// file, a turn it had ends its booking on the ticket's own room, and
    /// the request is a new arrival. A ticket that another gateway holds
    /// is read as one on file no more, and stands.
    ///
    /// A new arrival passes where no ticket of its band or a higher one
    /// waits and it fits. It takes a ticket otherwise, up to the
    /// admission's cap and ahead of the close. Its ticket waits the
    /// admission's longest wait, or the wait its request states is left
    /// where that is shorter. A new arrival whose host holds no request
    /// ([`Asked::holds`]) is refused where it would take a ticket, as at
    /// the cap.
    ///
    /// A band that an entry of the admission's hold names reads the
    /// entry's own two words ([`Held::of_entry`]). Its ticket waits the
    /// entry's longest wait. And it takes a ticket up to the entry's cap,
    /// counted over the entry's bands alone, beside the admission's cap
    /// over every band: at either, the admission's own refusal.
    ///
    /// Where an entry ages, its starved ticket that fits takes its turn
    /// ahead of a new arrival, whatever the arrival's band
    /// ([`File::starved_ahead`]). The arrival then passes with the room
    /// that is left, or takes a ticket.
    ///
    /// Under a controller a new arrival may state a ticket that an older
    /// leader minted ([`of_an_older_term`]), of which this file holds no
    /// ticket. It keeps that number: where it waits it is filed under
    /// it, so it stands in its band ahead of every ticket this leader
    /// mints, and it passes where it fits and no ticket ahead of that
    /// number waits. A number of this leader's own term, of a later one,
    /// or of a gateway's own ids is kept by no leader. Neither is a number
    /// this file holds a ticket under: a ticket that leaves the file at
    /// the ask gives up its number, and its request takes a new one.
    ///
    /// A request decided under an earlier document than the file last
    /// heard put in force is that document's alone: it passes with
    /// nothing booked, takes no ticket, and no ticket on file is its own.
    ///
    /// A new arrival's pass is answered apart ([`Admitted::Arrived`]), and
    /// the hold counts it, whatever ticket the request stated but one its
    /// host minted itself: that request was counted there. A pass at
    /// the stated ticket's turn is the ticket's, which was counted where
    /// it was issued. So is the pass of an earlier document's request
    /// that states a ticket. A ticket's answer says whether the file
    /// filed it at this ask ([`Admitted::Held`]): the hold counts a held
    /// request there, under a number it kept as under a new one.
    ///
    /// Under an entry that says an order other than `fifo`, the order may
    /// choose a ticket filed at this ask at once ([`File::fits_behind`]),
    /// under the same hold of the file's lock: the answer is the ticket
    /// all the same, and its request reads it, then the turn that came. An
    /// ask that states its waiting ticket again files nothing, and runs no
    /// pass. A ticket filed under an entry that says `tenant-fair` joins
    /// its tenant's line under that hold too, ahead of the pass
    /// ([`File::lines_up`]). One filed under an entry that says
    /// `smallest-first` is filed by its size there
    /// ([`File::files_by_size`]): the pass behind the filing reads it.
    ///
    /// Under entries that may put a placed request out, an arrival that
    /// states no ticket looks for one request to put out behind its
    /// filing, with the lock let go ([`Self::sought_behind`]). One byte of
    /// the entries says that a filing runs either row
    /// ([`BandEntries::files_apart`]).
    ///
    /// The file's own filing of a request that was put back states a word
    /// of its own ([`PUT_BACK`], [`Self::put_back`]). It is filed over a
    /// pool with no worker and over the spec's two caps, for the wait that
    /// is left to it ([`Asked::wait_left`]), by no entry's words, and with
    /// nothing booked: its part is booked at its ticket's turn, as any
    /// waiting ticket's is.
    ///
    /// Out of line: a request that fits with no lock runs none of it, and
    /// its step holds none of this body.
    #[inline(never)]
    pub(crate) fn admit(
        &self,
        asked: &Asked<'_>,
        room: &dyn Room,
        rooms: &impl Rooms,
        now: Instant,
    ) -> Admitted {
        let mut locked = self.file.lock();
        let file = &mut *locked;
        if rooms.number() < file.under {
            return Admitted::Passed { booked: None };
        }
        // The ticket the request states, where its gateway holds it and
        // the close did not end it: whether it is of the request's model
        // and pools, and of its admission too.
        let stated = asked.ticket.and_then(|id| {
            let ticket = file.tickets.get(&id)?;
            let theirs = ticket.gateway == asked.gateway && ticket.stands != Stands::Closed;
            let plan = *ticket.model == *asked.model && ticket.pools == asked.pools;
            let named = *ticket.admission == *asked.admission;
            theirs.then_some((id, plan, named, ticket.waiter.deadline, ticket.stands))
        });
        // The number the request keeps as a new arrival: one an older
        // leader minted, of which this file holds no ticket.
        let older = |id: &u64| of_an_older_term(*id, asked.minted_under);
        let kept = asked.ticket.filter(older);
        let kept = kept.filter(|id| !file.tickets.contains_key(id));
        match stated {
            Some((id, true, true, deadline, Stands::Waiting)) => {
                let left = deadline.saturating_duration_since(now);
                return Admitted::Held {
                    id,
                    max_wait_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
                    filed: false,
                };
            }
            // Its own at its turn, or a ticket that is not its own.
            Some((id, plan, ..)) => {
                if let Some((ticket, emptied)) = file.leave(id) {
                    // A turned ticket is its request's by its model and
                    // pools. The request had its turn: no admission holds
                    // it again, whichever one the document in force names
                    // for it.
                    let own = plan && matches!(ticket.stands, Stands::Turned(..));
                    // The turn's booking is the request's where it stands
                    // on the request's own room. One booked on an earlier
                    // document's room stood on load limits that went, and one
                    // booked on another admission's room ends there.
                    let on = room.number();
                    let booked = matches!(ticket.stands, Stands::Turned(_, Some(of)) if of == on);
                    if own && booked {
                        ticket.taken_up(room, now, asked.seed);
                        return Admitted::Passed {
                            booked: Some((ticket.part, ticket.pools)),
                        };
                    }
                    // The ask took the turn up where the request is the
                    // ticket's own: its end is a turn's, counted on the
                    // ticket's own room. Any other ticket that an ask
                    // hands back is given up.
                    let end = if own {
                        TicketEnd::Turn
                    } else {
                        TicketEnd::Client
                    };
                    file.left(&ticket, emptied, (end, now), rooms, now);
                    if own {
                        return Admitted::Passed { booked: None };
                    }
                }
            }
            None => {}
        }
        // A request that was put back is filed over a pool with no worker,
        // where its ticket's turn passes it as an arrival passes here. It
        // is filed over the spec's two caps too, for the wait that is left
        // to it, and by no entry's words. The ask's own word says that it
        // is one.
        let back = asked.minted_under == PUT_BACK;
        if room.unstaffed() && !back {
            return Admitted::Arrived { booked: None };
        }
        let mut terms = room.terms();
        let mut entries = room.entries();
        if back {
            terms.queue_size = u16::MAX;
            terms.queue_timeout = asked.wait_left.unwrap_or(terms.queue_timeout);
            entries = &BandEntries::NONE;
        }
        // The admission's record and the model's order, each with the key
        // it stands under: a ticket filed below bears those two names, and
        // joins by them with no second lookup of either.
        let mut on_file = file.held.get_key_value(asked.admission);
        let mut order_on_file =
            on_file.and_then(|(_, held)| held.orders.get_key_value(asked.model));
        let mut full = on_file.is_some_and(|(_, held)| held.waiting >= u32::from(terms.queue_size));
        let mut first = order_on_file.and_then(|(_, order)| order.first()).copied();
        // The two names, cloned early on one road alone: the pass of the
        // starved tickets below takes the file whole.
        let mut names = None;
        // A band's own words, where the admission's hold keeps an
        // entry: its ticket's longest wait, and its entry's cap, which
        // refuses as the admission's does. The answer says where the
        // entry's cap refused alone, with room left in the admission's.
        let mut band_alone = false;
        if !entries.is_empty() {
            // The tickets that an entry has tried first go ahead of a new
            // arrival too, where a ticket waits: out of line, and none of
            // it under a document whose entries do not age. That pass
            // answers what the arrival reads of the file behind it.
            let of_entry = if entries.ages() && first.is_some() {
                // A waiting ticket says that both records stand. Their
                // keys are cloned here and not read again behind the pass:
                // a second read of either map in this body took both out
                // of line, and every filing paid for the two calls,
                // counted with Callgrind.
                names = on_file
                    .zip(order_on_file)
                    .map(|((admission, _), (model, _))| (Arc::clone(admission), Arc::clone(model)));
                (on_file, order_on_file) = (None, None);
                let lent = (rooms.number(), terms.queue_size);
                let (of_entry, filled, heads) = file.starved_ahead(asked, room, lent, now);
                (full, first) = (filled, heads);
                of_entry
            } else {
                Held::of_entry(on_file.map(|(_, held)| held), asked.band, entries)
            };
            match of_entry {
                OfEntry::Unnamed => {}
                OfEntry::Waits(millis) => {
                    terms.queue_timeout = Duration::from_millis(millis.into());
                }
                OfEntry::Full => {
                    band_alone = !full;
                    full = true;
                }
            }
        }
        // A kept number stands where its order has it: behind a higher
        // band, and behind an older number of its own. A request that was
        // put back books nothing here: its part is booked at its ticket's
        // turn, as any waiting ticket's is.
        let ahead = back
            || first.is_some_and(|(Reverse(band), id)| match kept {
                Some(kept) => (Reverse(band), id) < (Reverse(asked.band), kept),
                None => band >= asked.band,
            });
        // The word first: a report that opens room behind the test below
        // reads it and wakes the order.
        room.waits(true);
        if !ahead && room.book(asked.part, asked.pools, asked.band) {
            room.waits(first.is_some());
            return Admitted::Arrived {
                booked: Some((asked.part, asked.pools)),
            };
        }
        if file.closed || full || !asked.holds {
            room.waits(first.is_some());
            let retry_after_secs = terms.hint(asked.seed);
            return if file.closed {
                Admitted::Closed { retry_after_secs }
            } else {
                // A request of a host that holds none is refused as at
                // the admission's cap, whatever its band's entry says.
                Admitted::Full {
                    retry_after_secs,
                    band_alone: band_alone && asked.holds,
                }
            };
        }
        let id = kept.unwrap_or_else(|| {
            file.issued += 1;
            number(asked.minted_under, file.issued, file.base)
        });
        let (admission, model) = names.unwrap_or_else(|| {
            let admission = match on_file {
                Some((admission, _)) => Arc::clone(admission),
                None => Arc::from(asked.admission),
            };
            let model = match order_on_file {
                Some((model, _)) => Arc::clone(model),
                None => Arc::from(asked.model),
            };
            (admission, model)
        });
        let held = file.held.entry(Arc::clone(&admission)).or_default();
        held.waiting += 1;
        held.orders
            .entry(Arc::clone(&model))
            .or_default()
            .join((Reverse(asked.band), id), asked);
        let wait = asked
            .wait_left
            .map_or(terms.queue_timeout, |left| left.min(terms.queue_timeout));
        let waiter = Arc::new(Waiter {
            end: AtomicU32::new(0),
            wake: Notify::new(),
            deadline: now + wait,
            seed: asked.seed,
            terms,
            taken: AtomicBool::new(false),
        });
        file.tickets.insert(
            id,
            Ticket {
                admission,
                model,
                band: asked.band,
                part: asked.part,
                pools: asked.pools,
                gateway: asked.gateway,
                stands: Stands::Waiting,
                issued: now,
                under: rooms.number(),
                counts: Counts::End,
                held_blocks: asked.held_blocks,
                charged_cached: 0,
                waiter,
            },
        );
        // The filing's rows beside the file's own, out of line: a document
        // whose entries all say `fifo`, and none of which may put a placed
        // request out, runs none of them. One byte says either: such a
        // document's filing reads it where it read the order's word, and
        // nothing more.
        //
        // A request that a later document lends files here ahead of that
        // document's push ([`Self::applied`]), by its own entries. Where
        // they do not say `smallest-first`, no row below raises its
        // ticket's issue, and until the push a pass by size on the rooms
        // in force asks the band's earliest ticket for every age behind it
        // ([`File::pass`]). So its issue is raised here, as a filing under
        // the word raises it ([`File::files_behind`]): one compare for a
        // request of the document in force.
        if rooms.number() != file.under {
            file.files_behind(id, asked, now);
        }
        if entries.files_apart() {
            if entries.puts_out() {
                return self.sought_behind(locked, asked, room, rooms.number(), now, (id, wait));
            }
            // The filing's pass, under this hold. Where an entry says
            // `tenant-fair` or `smallest-first`, the ticket joins its
            // tenant's line or is filed by its size ahead of that pass, in
            // a call of its own: the pass finds it there.
            if entries.own_filing() {
                file.lines_up(id, asked, room, rooms.number(), now);
            } else {
                file.fits_behind(asked, room, rooms.number(), now);
            }
        }
        Admitted::Held {
            id,
            max_wait_micros: u32::try_from(wait.as_micros()).unwrap_or(u32::MAX),
            filed: true,
        }
    }

    /// The filing's rows under entries that may put a placed request out
    /// (`can_preempt`), behind the filing of ticket `id` by [`Self::admit`],
    /// whose hold of the file's lock it takes over as `locked`. The
    /// filing's pass comes first, under that hold, where an entry says an
    /// order other than `fifo`. Then the arrival looks for one request to
    /// put out, with the lock let go ([`Self::sought`]). An arrival with
    /// that right states no ticket: an ask that keeps a number an older
    /// leader minted looks for nobody. The answer is the ticket, as the
    /// ask's own is: `wait` is its longest wait.
    ///
    /// Out of line and cold: a document whose entries state no such right
    /// runs none of it, and the ask keeps its own text beside one byte's
    /// test. Read in the ask's own body, the request's ticket stayed in a
    /// register through that body, and every filing paid seven
    /// instructions for it, counted with Callgrind.
    #[cold]
    #[inline(never)]
    fn sought_behind(
        &self,
        mut locked: MutexGuard<'_, File>,
        asked: &Asked<'_>,
        room: &dyn Room,
        lent: u64,
        now: Instant,
        (id, wait): (u64, Duration),
    ) -> Admitted {
        if room.entries().chooses() {
            // The ticket's line or its filing by size first, as its band's
            // order says.
            locked.lines_up(id, asked, room, lent, now);
        }
        drop(locked);
        if asked.ticket.is_none() {
            self.sought(id, room, asked.band, now);
        }
        Admitted::Held {
            id,
            max_wait_micros: u32::try_from(wait.as_micros()).unwrap_or(u32::MAX),
            filed: true,
        }
    }

    /// Behind the filing of ticket `id` under entries that may put a placed
    /// request out (`can_preempt`): what its arrival of `band` does beside
    /// the file's own rule, on its room `room`.
    ///
    /// The room says first, with no lock, what there is to do
    /// ([`Room::sought`]). An arrival whose request can never be listed,
    /// and that finds nobody listed under its entry, stops there: it takes
    /// the file's lock no second time.
    ///
    /// A ticket whose request may be listed tells the room from here on
    /// where that request takes the turn up ([`Counts::Listed`]).
    ///
    /// Where a request stands listed that the arrival may put out, and its
    /// ticket stands first in its order, the arrival looks for one request
    /// to put out, once ([`Room::put_out`]). No ticket of its band or of a
    /// higher one waits ahead of it there, and no entry's first ticket is
    /// starved ([`File::seeks`]): behind either, the room of a request put
    /// out would go to that ticket. The room is not kept for the arrival.
    /// Its ticket waits as any held request's does, and the end of the
    /// request put out hands the room to the order ([`Self::handed`]).
    ///
    /// The look runs with the file's lock let go: the list of the placed
    /// requests has its own, and no caller holds both.
    ///
    /// Out of line and cold, behind the filing of [`Self::admit`], whose
    /// hold of the file's lock is let go ahead of it
    /// ([`Self::sought_behind`]): the lock is taken again here, and a
    /// document whose entries state no such right runs none of this.
    #[cold]
    #[inline(never)]
    pub(crate) fn sought(&self, id: u64, room: &dyn Room, band: i32, now: Instant) {
        let (listed, looks) = room.sought(band);
        if !listed && !looks {
            return;
        }
        let seeker = self
            .file
            .lock()
            .seeks(id, (listed, looks), room.entries(), now);
        if let Some((part, pools, band)) = seeker {
            // The request put out may be one that a controller listed by its
            // lease: the put-out left that lease with this thread, and it is
            // taken here, in the same step. The session of the gateway that
            // holds it is told: the file is taken again for that list alone,
            // behind the look. A name that no list took is counted: no frame
            // carries it. A host's own request leaves no lease, and its
            // put-out takes the file no second time.
            #[cfg(feature = "controller")]
            if room.put_out(part, pools, band) {
                if let Some((gateway, lease)) = put_out::take_named() {
                    if !self.file.lock().name_out(gateway, lease) {
                        self.tries.untold();
                    }
                }
            }
            #[cfg(not(feature = "controller"))]
            room.put_out(part, pools, band);
        }
    }

    /// A request that an arrival put out ended: its room is handed to the
    /// order of its admission and `model`, in this call. `room` is the
    /// load limits the request stood listed on, whose requests book the
    /// pools `pools`.
    ///
    /// The order is woken by its own rule ([`File::wake`]), over a room
    /// that gives one booking with no word of the latch ([`Handed`]): the
    /// first ticket that the rule gives a turn takes it where its part
    /// fits under its band's ceiling, though a load limit stands crossed.
    /// A starved ticket goes first there, bands stay strict, and under
    /// `first-fit` the earliest ticket that fits goes. No second ticket
    /// takes a turn by it: the crossing stays until its mark.
    ///
    /// Nothing is handed on where the document in force lends other load
    /// limits for the two names: those sums are not the ones the request
    /// left.
    ///
    /// It answers whether the room is settled: a ticket took it, or the
    /// load limits are in force no more. `false` says that the room is
    /// owed still: no ticket took it in this call. Its caller says so to
    /// the list, and the upkeep's pass hands the room on
    /// ([`File::hand_owed`]).
    ///
    /// This is the one call that takes the file's lock at a placed
    /// request's end, and only a request that was put out makes it.
    #[cold]
    #[inline(never)]
    pub(crate) fn handed(
        &self,
        room: &LoadLimits,
        (model, pools): (&str, u8),
        rooms: &impl Rooms,
        now: Instant,
    ) -> bool {
        let lent = rooms.room(room.name(), model, pools);
        if !lent.is_some_and(|lent| lent.number() == room.number()) {
            return true;
        }
        let handed = Handed {
            room,
            left: Cell::new(true),
        };
        let ages = room.hold().entries.ages();
        let mut file = self.file.lock();
        file.wake(room.name(), model, &handed, ages, rooms.number(), now);
        !handed.left.get()
    }

    /// A request that an arrival put out ahead of its first byte waits
    /// again: its ticket is filed first in its own queue. `back` is the
    /// request as its listing kept it, and `rooms` the document in force,
    /// which may be a later one than placed the request.
    ///
    /// **Its place.** The ticket stands ahead of every waiting ticket of
    /// its band: its number is minted under the file's own word for it
    /// ([`PUT_BACK`]), under every arrival's number. While it waits, no
    /// ticket of its band passes it, under any order: no pass runs while
    /// it leads its order ([`File::chosen`]). Its number says both from
    /// the instant the ask files it ([`put_back`]), so no pass on another
    /// thread meets it as any other ticket. It joins no tenant's line and
    /// is not filed by size.
    ///
    /// **Its wait.** The longest wait of its queue, less what the request
    /// waited on a ticket before it was placed. Its age runs from this
    /// filing: it reads starved once it waited its queue's
    /// `starvation_threshold_ms` here. A ticket that read starved at its
    /// filing would take back, ahead of the arrival, the room that its own
    /// request's stop frees.
    ///
    /// **The caps.** It is filed whatever its queue's `size` and the
    /// scheduler's cap say: the request was placed, and a refusal here
    /// would end one that the document only meant to delay. Either count
    /// may stand over for it.
    ///
    /// **Its counts.** The answers of its admission count nothing for it:
    /// its first answer was counted. Its ticket's end is counted as any
    /// ticket's.
    ///
    /// **Who charged it.** The ticket states the document whose limits
    /// charged the request, as any ticket does: its turn's word gives back
    /// where that document is in force, and takes alone under any other
    /// ([`Self::turned_under`]). That is the document that issued the
    /// ticket the request first waited on ([`Carried::under`]). A request
    /// that passed with no ticket was charged by the document that lent
    /// the load limits that listed it. Where the document in force lends
    /// other load limits for it, or none, the ticket states the number
    /// under that document's: no document put in force from here bears it,
    /// so its turn's word takes alone.
    ///
    /// **Under a later document.** Where the document in force lends other
    /// load limits that hold the band, the ticket waits on those. Where it
    /// holds the band no more, the ticket's turn comes at once with
    /// nothing booked, as a pushed document turns a waiting ticket that it
    /// holds no more ([`Self::applied`]): that document decides the
    /// request and does not hold it.
    ///
    /// The ticket is filed by the file's own ask ([`Self::admit`]), which
    /// reads the ask's own word of it ([`PUT_BACK`]): it books nothing, and
    /// reads neither cap of the spec and no entry's word. A second filing
    /// beside the ask's own would give each of the ask's two inserts a
    /// second caller. The ask is handed the load limits themselves
    /// ([`PutBack::lent`]), as every filing hands them: handed a room of a
    /// second kind, it read six of the room's words by calls out of line,
    /// at each filing and at each turn's take-up, counted with Callgrind.
    /// The ask writes the document in force as the one that charged. Where
    /// another one did, or the document in force holds the band no more,
    /// the file's lock is taken once more for that. No ask takes the
    /// ticket up in between: its number is known to nobody until this call
    /// ends.
    ///
    /// Out of line and cold: only a request that was put out comes here.
    #[cold]
    #[inline(never)]
    pub(crate) fn put_back(&self, back: &PutBack<'_>, rooms: &impl Rooms, now: Instant) -> Back {
        let admission = back.room.name();
        // The load limits that the ticket waits on: those that the document
        // in force lends, and else the ones that listed the request.
        let on = back.lent.unwrap_or(back.room);
        // The queue's own longest wait, as an arrival of the band reads
        // it, less the wait that the request's first ticket ended.
        let hold = on.hold();
        let own = hold.entries.of_band(back.band);
        let timeout = own.map_or(hold.queue_timeout_ms, |own| own.queue_timeout_ms);
        let timeout = Duration::from_millis(timeout.into());
        let asked = Asked {
            admission,
            model: back.model,
            band: back.band,
            part: back.part,
            pools: back.pools,
            seed: back.carried.seed,
            tenant: 0,
            ticket: None,
            wait_left: Some(timeout.saturating_sub(back.carried.waited)),
            minted_under: PUT_BACK,
            holds: true,
            gateway: GatewayId::LOCAL,
            held_blocks: back.carried.held_blocks,
        };
        let filed = self.admit(&asked, on, rooms, now);
        let (id, max_wait_micros) = match filed {
            Admitted::Held {
                id,
                max_wait_micros,
                ..
            } => (id, max_wait_micros),
            Admitted::Passed { .. } => return Back::Earlier,
            // No request that was put back passes as an arrival: the ask
            // books nothing for it.
            Admitted::Full { .. } | Admitted::Closed { .. } | Admitted::Arrived { .. } => {
                return Back::Refused;
            }
        };
        // The document whose limits charged the request. One that passed
        // with no ticket was charged by the document that lent the load
        // limits that listed it: the one in force where it lends those
        // very load limits, and else an earlier one, which no number in
        // force names.
        let in_force = rooms.number();
        let lent = back.lent;
        let same = lent.is_some_and(|lent| lent.number() == back.room.number());
        let charged_under = match back.carried.under {
            Some(issued) => issued,
            None if same => in_force,
            None => in_force.wrapping_sub(1),
        };
        if charged_under != in_force || lent.is_none() {
            let mut file = self.file.lock();
            let file = &mut *file;
            if let Some(ticket) = file.tickets.get_mut(&id) {
                ticket.under = charged_under;
                if lent.is_none() && ticket.stands == Stands::Waiting {
                    ticket.turn(now, None);
                    if let Some(held) = file.held.get_mut(admission) {
                        if let Some(order) = held.orders.get_mut(back.model) {
                            order.leave(&(Reverse(back.band), id), ticket);
                        }
                        held.waiting = held.waiting.saturating_sub(1);
                    }
                }
            }
        }
        Back::Filed {
            id,
            max_wait_micros,
        }
    }

    /// The wait of a request that was put back is let go
    /// ([`Self::put_back`]): ticket `id` leaves the file, where no host
    /// waits on it and no host's wait read its turn ([`Waiter::taken`]).
    /// Its host never took its turn, so it read no ticket off that wait,
    /// or let the wait go ahead of the taking. The ticket may wait still,
    /// or its turn may have come unread: that turn's booking ends here,
    /// not behind the dispatch deadline, and its order is woken. A load
    /// limit that stood crossed under the booking stays shut until its
    /// mark, as behind any give-up: the next ticket then takes the room at
    /// the upkeep's next pass. The ticket's end counts nothing: no client
    /// gave a held request up, and a host that answers such a request
    /// itself would else count one give-up for each request that was put
    /// out.
    ///
    /// A ticket that a turn's wait stands on is that wait's, which gives
    /// it up where it is dropped ([`Leaving`]). A turn that a host's wait
    /// read is that host's to take up, and ends at the upkeep where no ask
    /// does ([`Self::sweep`]).
    ///
    /// `false` where the call is lent an earlier document than the file
    /// last heard put in force. It takes nothing off then, and its caller
    /// asks once more under the document in force
    /// ([`InProcess::untaken`]): a ticket left on file there would stand
    /// first in its queue with nobody to take its turn.
    pub(crate) fn give_up_untaken(&self, id: u64, rooms: &impl Rooms, now: Instant) -> bool {
        let mut file = self.file.lock();
        if rooms.number() < file.under {
            return false;
        }
        // The count is read first: a wait that read the turn wrote its
        // word ahead of letting the waiter go. The count's own read orders
        // nothing, so a fence stands behind it: it pairs with that letting
        // go, and the word is then read as the wait wrote it.
        let untaken = |ticket: &Ticket| {
            if Arc::strong_count(&ticket.waiter) != 1 {
                return false;
            }
            fence(Ordering::Acquire);
            match ticket.stands {
                Stands::Waiting => true,
                Stands::Turned(..) => !ticket.waiter.taken.load(Ordering::Acquire),
                Stands::Closed => false,
            }
        };
        if file.tickets.get(&id).is_some_and(untaken) {
            if let Some((mut ticket, emptied)) = file.leave(id) {
                ticket.counts = Counts::Nothing;
                file.left(&ticket, emptied, (TicketEnd::Client, now), rooms, now);
            }
        }
        true
    }

    /// What the host of ticket `id` waits on: `None` where the ticket is
    /// on file no more.
    pub(crate) fn waiter(&self, id: u64) -> Option<Arc<Waiter>> {
        let file = self.file.lock();
        file.tickets
            .get(&id)
            .map(|ticket| Arc::clone(&ticket.waiter))
    }

    /// Whether ticket `id` stands turned and is a request's own: of its
    /// `model` and its `pools`, whichever admission the document in force
    /// names for the request. It is the test a request that hands a ticket
    /// back passes on ([`Self::admit`]), read here with nothing taken. The
    /// limits' step asks it ahead of the hold, of a ticket that the
    /// engine's own call carried: the request of such a ticket was charged
    /// when it took the ticket, and every other request is a new arrival
    /// to the limits. The hold takes it for one too, but where its ticket
    /// still waits under its own admission: that ticket is answered again.
    ///
    /// The admission's name is not asked, as that pass asks none: a request
    /// that had its turn behind an apply that names its admission otherwise
    /// is held by no admission again, and is charged by none again.
    pub(crate) fn turned_for(&self, id: u64, model: &str, pools: u8) -> bool {
        self.turned_under(id, model, pools).is_some()
    }

    /// [`Self::turned_for`], answered by the number of the document that
    /// issued the ticket ([`Rooms::number`]): the limits of that document
    /// charged its request. The limits' step that keeps the word of a
    /// charge asks it. A turn under the document that issued the ticket
    /// is trued up both ways, and a turn behind a pushed document takes
    /// alone: a limit may have begun to count tokens since the charge.
    pub(crate) fn turned_under(&self, id: u64, model: &str, pools: u8) -> Option<u64> {
        let file = self.file.lock();
        let ticket = file.tickets.get(&id)?;
        let own = matches!(ticket.stands, Stands::Turned(..))
            && *ticket.model == *model
            && ticket.pools == pools;
        own.then_some(ticket.under)
    }

    /// [`Self::turned_under`], with the tokens that the limits charged the
    /// ticket's request as cached ([`Self::charged_cached`]): the limits'
    /// step asks it under a list that takes an estimate, and the word made
    /// again for the turn keeps that part. So the turn's end corrects each
    /// input budget by what the ticket's request was charged.
    pub(crate) fn turned_charged(&self, id: u64, model: &str, pools: u8) -> Option<(u64, u32)> {
        let file = self.file.lock();
        let ticket = file.tickets.get(&id)?;
        let own = matches!(ticket.stands, Stands::Turned(..))
            && *ticket.model == *model
            && ticket.pools == pools;
        own.then_some((ticket.under, ticket.charged_cached))
    }

    /// Keeps on ticket `id` the tokens that the limits charged its request
    /// as cached, `cached` of them: said by the decision that issued the
    /// ticket, behind its issue, where that decision charged by an
    /// estimate. The request's turn reads it ([`Self::turned_charged`]).
    /// Nothing is kept for a ticket on file no more.
    pub(crate) fn charged_cached(&self, id: u64, cached: u32) {
        let mut file = self.file.lock();
        if let Some(ticket) = file.tickets.get_mut(&id) {
            ticket.charged_cached = cached;
        }
    }

    /// Whether ticket `id` is the own ticket of a request that `gateway`
    /// asks its controller for, as the hold reads one that such an ask
    /// states ([`Self::admit`]): `gateway` holds it, it is of the request's
    /// `model` and its `pools`, and it stands turned, whichever admission
    /// the document in force names for the request, or it still waits
    /// under `admission`, the request's own. The hold passes the first and
    /// answers the second its ticket again: a gateway asks its controller
    /// again while its ticket waits. It is read here with nothing taken.
    /// The limits' step asks it ahead of the hold, of a ticket that a
    /// controller's word of the ask states: the request of such a ticket
    /// was charged when it took the ticket, and every other request is a
    /// new arrival to the limits, as it is to the hold.
    ///
    /// The admission's name is not asked of a turned ticket, as that pass
    /// asks none ([`Self::turned_for`]). A ticket that another gateway
    /// holds is no word of the request: the gateway that states it is
    /// charged as a new arrival.
    pub(crate) fn own_for(
        &self,
        id: u64,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> bool {
        self.own_under(id, gateway, admission, model, pools)
            .is_some()
    }

    /// [`Self::own_for`], answered by the number of the document that
    /// issued the ticket ([`Rooms::number`]): the limits of that document
    /// charged its request. The limits' step that keeps the word of a
    /// charge asks it of a ticket that a controller's word of the ask
    /// states, as it asks [`Self::turned_under`] of a ticket that the
    /// engine's own call carried. A turn under the document that issued
    /// the ticket is trued up both ways, and a turn behind a pushed
    /// document takes alone.
    pub(crate) fn own_under(
        &self,
        id: u64,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<u64> {
        let file = self.file.lock();
        let ticket = file.tickets.get(&id)?;
        let plan = *ticket.model == *model && ticket.pools == pools;
        let stands = match ticket.stands {
            Stands::Turned(..) => true,
            Stands::Waiting => *ticket.admission == *admission,
            Stands::Closed => false,
        };
        (ticket.gateway == gateway && plan && stands).then_some(ticket.under)
    }

    /// The count that ticket `id` keeps of its request's first call
    /// ([`Asked::held_blocks`]), for the ask that hands the ticket back.
    /// That ask states the count in the place of an estimate of its own,
    /// so its match finds the binding that the first call found. The count
    /// is read ahead of the request's binding, with nothing taken, where
    /// the ticket is the request's word as [`Self::admit`] reads one:
    /// `gateway` holds it, the close did not end it, and it is of the
    /// request's `model`. Its pools and its admission are a binding's to
    /// say, and the ask has found none yet.
    ///
    /// A ticket whose own call took no estimate keeps zero: its request
    /// reads as uncached whole at its turn, where a document put in force
    /// since matches by the estimate. `None` for any other ticket and for
    /// one on file no more: the ask then takes an estimate of its own.
    pub(crate) fn held_blocks(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u16> {
        let file = self.file.lock();
        let ticket = file.tickets.get(&id)?;
        let theirs = ticket.gateway == gateway && ticket.stands != Stands::Closed;
        (theirs && *ticket.model == *model).then_some(ticket.held_blocks)
    }

    /// The host gives ticket `id` up, whatever its state: its client left,
    /// or its turn came and the host places its request no more. A call
    /// that is lent an earlier document than the file last heard put in
    /// force takes nothing off: the ticket ends at the upkeep, as one
    /// nobody waited on, on the rooms of the document in force.
    pub(crate) fn give_up(&self, id: u64, rooms: &impl Rooms, now: Instant) {
        let mut file = self.file.lock();
        if rooms.number() < file.under {
            return;
        }
        if let Some((ticket, emptied)) = file.leave(id) {
            file.left(&ticket, emptied, (TicketEnd::Client, now), rooms, now);
        }
    }

    /// [`Self::give_up`] at the word of the gateway `by`, under a
    /// controller: a ticket that another gateway holds stands. `false`
    /// where the call is lent an earlier document than the file last
    /// heard put in force. It takes nothing off then, as there, and its
    /// caller asks once more under the document in force.
    #[cfg(feature = "controller")]
    pub(crate) fn give_up_of(
        &self,
        by: GatewayId,
        id: u64,
        rooms: &impl Rooms,
        now: Instant,
    ) -> bool {
        let mut file = self.file.lock();
        if rooms.number() < file.under {
            return false;
        }
        let own = |ticket: &Ticket| ticket.gateway == by;
        if file.tickets.get(&id).is_some_and(own) {
            if let Some((ticket, emptied)) = file.leave(id) {
                file.left(&ticket, emptied, (TicketEnd::Client, now), rooms, now);
            }
        }
        true
    }

    /// The list of the turns of the tickets `gateway` holds, as a session
    /// that starts takes it: its session with a controller waits on it
    /// and tells it ([`Turned`]). Every ticket of the gateway whose turn
    /// stands is listed again where it is listed no more, in the order
    /// the turns came. A session before this one may have taken a turn
    /// that its stream never carried, and nothing else tells that turn
    /// again. A host's own ticket is listed nowhere.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn turned_of(&self, gateway: GatewayId) -> Arc<Turned> {
        let mut file = self.file.lock();
        let turned = Arc::clone(file.turned.entry(gateway).or_default());
        let theirs = gateway != GatewayId::LOCAL;
        let stands = |(&id, ticket): (&u64, &Ticket)| {
            let own = theirs && ticket.gateway == gateway;
            ticket.place(id).filter(|_| own)
        };
        turned.also(file.tickets.iter().filter_map(stands));
        turned
    }

    /// A controller lets the gateway `gateway` go. Every ticket it holds
    /// leaves the file, whatever its state, and so does the list of its
    /// turns. A turn that stood booked ends its booking, and each order a
    /// ticket left is woken. Each ticket's end is counted as its host's
    /// give-up ([`TicketEnd::Client`]): the gateway that held it is gone.
    ///
    /// `false` where the call is lent an earlier document than the file
    /// last heard put in force. It takes nothing off then, as
    /// [`Self::give_up`], and its caller asks once more under the
    /// document in force.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn let_go(&self, gateway: GatewayId, rooms: &impl Rooms, now: Instant) -> bool {
        let mut file = self.file.lock();
        if rooms.number() < file.under {
            return false;
        }
        let gone = file.held_by(gateway);
        file.leave_as_given_up(gone, rooms, now);
        // The list goes last. A ticket that leaves can give the next
        // turn to another of the gateway's, listed until its own leave.
        file.turned.remove(&gateway);
        true
    }

    /// [`Self::let_go`] for a gateway that stays: a session of it says
    /// that the gateway holds nothing, as a process that started again
    /// under the gateway's name holds nothing. Its tickets are those of
    /// requests that are gone, and each leaves as where the gateway goes.
    ///
    /// The list of the gateway's turns stays, as the gateway does. Each
    /// ticket that leaves takes its own place off it ([`File::leave`]), so
    /// the list holds none of them behind the call. A session of the
    /// gateway is told the turns of its later tickets through that list,
    /// whether it took the list ahead of this call or behind it
    /// ([`Self::turned_of`]).
    ///
    /// `replaced` says whether a newer session of the gateway took the
    /// place of the one that said so. A session that was replaced takes
    /// nothing off. The word is asked under the file's lock, behind the
    /// read of the gateway's tickets and ahead of the first that leaves.
    /// A ticket that an ask of the newer session took stands in that read
    /// only where that session took the place first, so no ticket of the
    /// newer session leaves here.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn let_go_unless(
        &self,
        gateway: GatewayId,
        rooms: &impl Rooms,
        now: Instant,
        replaced: impl FnOnce() -> bool,
    ) -> bool {
        let mut file = self.file.lock();
        if rooms.number() < file.under {
            return false;
        }
        let gone = file.held_by(gateway);
        if replaced() {
            return true;
        }
        file.leave_as_given_up(gone, rooms, now);
        true
    }

    /// The longest wait of ticket `id` passed: it leaves the file, and the
    /// answer is its refusal's hint, drawn from the range in force. `None`
    /// where the ticket waits no more: its turn came first, or it left.
    pub(crate) fn waited(&self, id: u64, rooms: &impl Rooms, now: Instant) -> Option<u16> {
        let mut file = self.file.lock();
        if file.tickets.get(&id)?.stands != Stands::Waiting {
            return None;
        }
        let (ticket, emptied) = file.leave(id)?;
        let end = (TicketEnd::Waited, ticket.waiter.deadline);
        file.left(&ticket, emptied, end, rooms, now);
        let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
        let terms = room.map_or(ticket.waiter.terms, |room| room.terms());
        Some(terms.hint(ticket.waiter.seed))
    }

    /// Closes the step: every waiting ticket ends, with its retry hint,
    /// and no ticket is issued from here. The answer is how many ended, at
    /// the close that closes the step. A later close finds it closed and
    /// answers `None`. Every ticket on file is counted here, as
    /// closed: its host's give-up, which follows, counts none. A turn
    /// that no ask took up yet is counted too, by the wait that ran to
    /// it. It stands, and the ask that takes it up counts none. A ticket
    /// that a later document holds no more, where the file has not
    /// heard of that document yet, is counted under its admission's name
    /// ([`Rooms::unheld`]).
    pub(crate) fn close(&self, rooms: &impl Rooms, now: Instant) -> Option<usize> {
        let mut file = self.file.lock();
        let file = &mut *file;
        let first = !file.closed;
        file.closed = true;
        let mut ended = 0;
        for ticket in file.tickets.values_mut() {
            if ticket.stands == Stands::Closed {
                continue;
            }
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            match &room {
                Some(room) => ticket.ended(room, TicketEnd::Closed, now),
                None if ticket.counts != Counts::Nothing => {
                    let waited = ticket.waited(now);
                    rooms.unheld(&ticket.admission, ticket.band, TicketEnd::Closed, waited);
                }
                None => {}
            }
            ticket.counts = Counts::Nothing;
            if ticket.stands == Stands::Waiting {
                let terms = room.map_or(ticket.waiter.terms, |room| room.terms());
                let hint = u32::from(terms.hint(ticket.waiter.seed));
                ticket.stands = Stands::Closed;
                ticket.waiter.end(CLOSED | hint << 8);
                ended += 1;
            }
        }
        for (admission, model, pools) in file.orders() {
            if let Some(room) = rooms.room(&admission, &model, pools) {
                room.waits(false);
            }
        }
        // No ticket waits behind the close: each leaves its order by its
        // record, as a pushed document's turned tickets do.
        let tickets = &file.tickets;
        for held in file.held.values_mut() {
            held.waiting = 0;
            for order in held.orders.values_mut() {
                order.keep_waiting(tickets);
            }
        }
        first.then_some(ended)
    }

    /// A later document is in force. A ticket keeps its place where that
    /// document's admission of its name still holds its band for its model,
    /// and the later load limits decide its turn. Those load limits count
    /// no worker until a request asks a list of the model: one such ticket
    /// a pass of the load limits takes its turn with nothing booked, and
    /// its request has the list asked ([`Room::unlisted`]). Any other
    /// ticket's turn comes at once, with nothing booked: the later document
    /// decides its request and does not hold it. A turn that stood booked
    /// the load limits that went. It names their room, so no call ends that
    /// booking on the later load limits or hands it to a request of the
    /// later document ([`Stands::Turned`]). The orders are woken on the
    /// later document's rooms from here ([`File::under`]).
    ///
    /// The end of a ticket the later document holds no more is counted
    /// here, as a turn, under its admission's name ([`Rooms::unheld`]):
    /// that document's step of the name does not decide its request, and
    /// an ask that hands the ticket back later counts none. So is the end
    /// of a ticket whose turn stood and whose band the later document
    /// holds no more: as aged, where that turn came to it starved
    /// ([`Ticket::counted_as`]).
    ///
    /// A ticket that keeps its place reads the later room's word of its
    /// band ([`Room::sought`]): whether its request may be listed where it
    /// takes the turn up ([`Counts::Listed`]). The document that filed the
    /// ticket may have said otherwise. A ticket whose turn came to it
    /// starved keeps its own word, and so does one that counts nothing.
    /// The ticket of a request that was put back never takes the word
    /// ([`put_back`]): that request is listed no more, under any document.
    pub(crate) fn applied(&self, rooms: &impl Rooms, now: Instant) {
        let mut file = self.file.lock();
        let file = &mut *file;
        file.under = file.under.max(rooms.number());
        for (&id, ticket) in &mut file.tickets {
            if ticket.stands == Stands::Closed {
                continue;
            }
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            if let Some(room) = room.filter(|room| room.holds(ticket.band)) {
                if matches!(ticket.counts, Counts::End | Counts::Listed) && !put_back(id) {
                    let (listed, _) = room.sought(ticket.band);
                    ticket.counts = if listed { Counts::Listed } else { Counts::End };
                }
                continue;
            }
            if ticket.counts != Counts::Nothing {
                let (end, waited) = (ticket.counted_as(TicketEnd::Turn), ticket.waited(now));
                rooms.unheld(&ticket.admission, ticket.band, end, waited);
                ticket.counts = Counts::Nothing;
            }
            if ticket.stands == Stands::Waiting {
                ticket.turn(now, None);
                File::tell(&mut file.turned, ticket, id);
            }
        }
        let tickets = &file.tickets;
        for held in file.held.values_mut() {
            for order in held.orders.values_mut() {
                let left = u32::try_from(order.keep_waiting(tickets)).unwrap_or(u32::MAX);
                held.waiting = held.waiting.saturating_sub(left);
            }
        }
        file.sized_again(rooms);
        file.wake_all(rooms, now);
    }

    /// Room may have opened in any load limit: a load report landed. Each order
    /// that holds a ticket is woken on the room in force. A file that
    /// holds no ticket is read and left.
    pub(crate) fn reported(&self, rooms: &impl Rooms, now: Instant) {
        let mut file = self.file.lock();
        if !file.tickets.is_empty() {
            file.wake_all(rooms, now);
        }
    }

    /// The upkeep's pass, once a second. A turn that no ask followed
    /// within a lease's dispatch deadline ends as abandoned, and its
    /// booking with it. A ticket nobody waited on ends that long behind
    /// its longest wait. Each order is then woken on the room in force:
    /// time is no event of a load limit. A pass that is lent an earlier
    /// document than the file last heard put in force changes nothing:
    /// the next one reads the document in force.
    pub(crate) fn sweep(&self, rooms: &impl Rooms, now: Instant) {
        let mut file = self.file.lock();
        if file.tickets.is_empty() || rooms.number() < file.under {
            return;
        }
        let stale = |ticket: &Ticket| {
            let since = match ticket.stands {
                Stands::Turned(at, _) => at,
                Stands::Waiting | Stands::Closed => ticket.waiter.deadline,
            };
            now.saturating_duration_since(since) >= DISPATCH_TTL
        };
        let gone: Vec<u64> = file
            .tickets
            .iter()
            .filter(|(_, ticket)| stale(ticket))
            .map(|(&id, _)| id)
            .collect();
        for id in gone {
            if let Some((ticket, emptied)) = file.leave(id) {
                let end = match ticket.stands {
                    Stands::Turned(..) => TicketEnd::Abandoned,
                    Stands::Waiting | Stands::Closed => TicketEnd::Waited,
                };
                file.left(&ticket, emptied, (end, ticket.waiter.deadline), rooms, now);
            }
        }
        // A room that a request put out left owed goes to its order first,
        // over a load limit that still stands crossed.
        file.hand_owed(rooms, now);
        file.wake_all(rooms, now);
    }

    /// The tickets that wait now, by admission: the count each admission's
    /// cap is held against. A ticket whose turn came waits no more, taken
    /// up or not, and is not in it. A scrape's read, under the file's lock.
    pub(crate) fn waiting(&self) -> Vec<(Arc<str>, u32)> {
        let file = self.file.lock();
        let held = file.held.iter();
        held.map(|(admission, held)| (Arc::clone(admission), held.waiting))
            .collect()
    }
}

/// The document in force lends the load limits its engine keeps for an
/// admission of the name and a model, where that admission holds requests
/// and the model's bindings name it: made where the model was not asked
/// under the document yet, so a ticket of an earlier document keeps its
/// place. Such load limits count no worker until a list of the model is asked.
impl Rooms for InForce {
    type Room<'a> = Arc<LoadLimits>;

    fn room(&self, admission: &str, model: &str, pools: u8) -> Option<Arc<LoadLimits>> {
        let engine = self.spec.engine();
        let phase = if pools & DECODES == 0 {
            Phase::Single
        } else {
            Phase::Prefill
        };
        engine.admitted()?.room(engine, admission, model, phase)
    }

    fn number(&self) -> u64 {
        // A request that names its profile is decided under a document
        // of its own number, held beside the one in force: the file
        // reads both as that one.
        self.thread_keeps_under
    }

    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
        if let Some(admitted) = self.spec.engine().admitted() {
            admitted.ticket_ended(admission, band, end, waited);
        }
    }
}

/// A host's wait on a ticket, from the call that asks for it
/// ([`InProcess::turn_of`]). Dropped while it waits, polled or not, it
/// gives the ticket up: its host let the request go, as where its client
/// left.
struct Leaving {
    engine: &'static InProcess,
    id: u64,
    waits: bool,
}

impl Drop for Leaving {
    fn drop(&mut self) {
        if self.waits {
            self.engine.given_up(self.id);
        }
    }
}

impl InProcess {
    /// [`InProcess::turn`] for the ticket of number `id`. The wait
    /// stands from this call, and not from its first poll: the guard that
    /// gives the ticket up is made here, and the future answered holds
    /// it. So a wait dropped before any poll, as by a host whose other
    /// arm was ready first, gives the ticket up as any other does.
    ///
    /// A ticket a controller issued waits here too, under the same
    /// guard. Its waiter is the one its link tells the turn
    /// ([`Self::asked_waiter`]), and the file of such tickets reads the
    /// wait's end ([`Self::asked_turned`]).
    pub(super) fn turn_of(&'static self, id: u64) -> impl Future<Output = Turn> {
        let waiter = self.tickets.waiter(id);
        #[cfg(feature = "follower")]
        let waiter = waiter.or_else(|| self.asked_waiter(id));
        let wait = Leaving {
            engine: self,
            id,
            waits: waiter.is_some(),
        };
        async move {
            // The guard whole is the future's own: named by a field
            // alone, the block would take that field and leave the guard
            // to end with this call.
            let mut wait = wait;
            let Some(waiter) = waiter else {
                return Turn::Now;
            };
            let ended = waiter.ended().await;
            wait.waits = false;
            #[cfg(feature = "follower")]
            if let Some(turn) = self.asked_turned(id, &waiter, ended) {
                return turn;
            }
            // The host has the turn from the answer that says so: the
            // waiter keeps that word ahead of the answer.
            match ended {
                Wait::Now => {
                    waiter.take();
                    Turn::Now
                }
                Wait::Closed { retry_after_secs } => {
                    self.given_up(id);
                    Turn::Closed { retry_after_secs }
                }
                Wait::Late => match self.tickets.waited(id, &*self.in_force(), Instant::now()) {
                    Some(retry_after_secs) => Turn::Waited { retry_after_secs },
                    // Its turn came as its longest wait ran out.
                    None if waiter.read() == Some(Wait::Now) => {
                        waiter.take();
                        Turn::Now
                    }
                    None => Turn::Waited {
                        retry_after_secs: waiter.hint(),
                    },
                },
            }
        }
    }

    /// [`InProcess::give_up`] for the ticket of number `id`. One that a
    /// controller issued is given up at that controller, as abandoned.
    pub(super) fn given_up(&self, id: u64) {
        #[cfg(feature = "follower")]
        if self.asked_ended(id, Some(ReleaseReason::Abandoned)) {
            return;
        }
        self.tickets.give_up(id, &*self.in_force(), Instant::now());
    }

    /// Gives up the ticket of number `id` at the word of `gateway`: its
    /// `Released` names it to a controller, or the answer that minted it
    /// did not leave. A ticket that another gateway holds stands, and so
    /// does one on file no more.
    ///
    /// A push between this call's read of the document and the file's
    /// lock lends the file an earlier document. The call then asks once
    /// more, under the document in force.
    #[cfg(feature = "controller")]
    pub(crate) fn given_up_by(&self, gateway: GatewayId, id: u64) {
        let now = Instant::now();
        once_more(|| self.tickets.give_up_of(gateway, id, &*self.in_force(), now));
    }

    /// The list of the turns of the tickets `gateway` holds: what its
    /// session with a controller waits on and tells
    /// ([`Tickets::turned_of`]).
    #[cfg(feature = "controller")]
    pub(crate) fn turned_of(&self, gateway: GatewayId) -> Arc<Turned> {
        self.tickets.turned_of(gateway)
    }

    /// Drops every ticket of `gateway`, which its controller lets go
    /// ([`Tickets::let_go`]). It asks once more where a push lent the
    /// file an earlier document, as [`Self::given_up_by`].
    #[cfg(feature = "controller")]
    pub(crate) fn let_go(&self, gateway: GatewayId) {
        let now = Instant::now();
        once_more(|| self.tickets.let_go(gateway, &*self.in_force(), now));
    }

    /// Drops every ticket of `gateway` behind the word of a session that
    /// says its gateway holds nothing ([`Tickets::let_go_unless`]), and
    /// none where `replaced` says that a newer session took that
    /// session's place. It asks once more as [`Self::let_go`] does.
    #[cfg(feature = "controller")]
    pub(crate) fn let_go_unless(&self, gateway: GatewayId, replaced: impl Fn() -> bool) {
        let now = Instant::now();
        once_more(|| {
            self.tickets
                .let_go_unless(gateway, &*self.in_force(), now, &replaced)
        });
    }

    /// [`InProcess::close_admission`]. The close that closes the step
    /// writes one line to the log, with the requests it refuses: the
    /// tickets it ended. It is written where the document in force turns
    /// an admission on, a close that refuses nobody too, and wherever
    /// the close ended a ticket. A close that ended none under a document
    /// with no admission is silent, and so is every later close.
    /// A ticket a controller issued ends at every close, and the load limit
    /// counts it with the engine's own.
    pub(super) fn close_tickets(&self) {
        let in_force = self.in_force();
        let own = self.tickets.close(&*in_force, Instant::now());
        // A controller's tickets end at every close, a later one too. The
        // close that closes the step counts them with the engine's own.
        #[cfg(feature = "follower")]
        let own = {
            let asked = self.asked_closed();
            own.map(|own| own + asked)
        };
        let Some(refused) = own else {
            return;
        };
        if refused > 0 || in_force.spec.engine().admitted().is_some() {
            info!(refused, "the admission step closed");
        }
        // Where a controller's engine named leases to be put out, the
        // close says where its counts of them ended.
        #[cfg(feature = "controller")]
        self.tickets.tries.say(None);
    }

    /// Counts `frames` frames that left a session of a controller, each
    /// naming one lease to be put out ([`Tries`]).
    #[cfg(feature = "controller")]
    pub(crate) fn named_sent(&self, frames: usize) {
        let frames = u64::try_from(frames).unwrap_or(u64::MAX);
        self.tickets.tries.sent(frames);
    }

    /// What the engine counted of the leases it named to be put out
    /// ([`Tries`]): the frames sent, the requests put out, and the tries
    /// lost.
    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn tries(&self) -> [u64; 3] {
        let [sent, put_out, lost, _] = self.tickets.tries.read();
        [sent, put_out, lost]
    }

    /// The names that the engine counted as carried by no frame
    /// ([`Tries`]).
    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn untold(&self) -> u64 {
        let [.., untold] = self.tickets.tries.read();
        untold
    }

    /// The upkeep's word of those counts: one line of the log a minute at
    /// the most, while a count moved ([`Tries::say`]).
    #[cfg(feature = "controller")]
    pub(super) fn say_tries(&self, now: Instant) {
        self.tickets.tries.say(Some(now));
    }
}

/// Asks `ask` once more where it answers that it was not taken, and no
/// more than that: the second ask reads the document in force.
pub(super) fn once_more(ask: impl Fn() -> bool) {
    if !ask() {
        ask();
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/tickets/tests.rs"]
mod tests;
