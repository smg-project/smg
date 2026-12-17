//! The wait queue of the admission step, in the engine's own process.
//!
//! Terms used below. A *band* is a priority level; a *held band* is one the admission
//! queues ([`Room::holds`]). A *room* is one admission's load limits for one model under one
//! spec ([`Room`]). To *book* is to take a turn. The *file* is the table
//! of tickets ([`Tickets`]); an order's *head* is its first ticket. A *turn* is the grant that
//! lets a waiting ticket's request go (the ticket is then *granted*); the request *takes the
//! turn up* when it comes back to be decided. The *spec in force* is the latest the file saw
//! applied ([`File::under`]); a call is *lent* the spec it runs under, which may be older. A
//! *local* request is one of this process (`GatewayId::LOCAL`). The *upkeep* is the engine's
//! pass once a second ([`Tickets::sweep`]).
//!
//! A held-band request that does not fit takes a ticket ([`Tickets::admit`]); a local
//! request awaits [`Waiter::ended`]. Under a controller nobody waits here: the turn is
//! listed for the ticket's gateway ([`Turned`]) and its session tells the gateway. The
//! gateway's own engine keeps the controller's tickets beside this file (`asked`).
//!
//! A ticket's band is its queue's own priority ([`BandEntries::queue_of`]): the request's
//! number picks the queue and plays no part behind that, so a queue's tickets stand by
//! arrival. The number stays on the ticket for counts ([`Ticket::stated`]).
//!
//! A turn reserves a worker count on each pool until the pick or give-up.
//! Only the room that granted it can release it. A starved ticket goes
//! first. Otherwise the queue chooses within the highest waiting band.
//!
//! The file outlives a spec. Only the current spec wakes orders. A call
//! using an older spec leaves a granted ticket for upkeep. Count each
//! ticket's end once, including a granted ticket still on file at close.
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
    charged_here::{ChargedHere, Paid},
    first_fit::FirstFit,
    order::{Asks, Chooses, Look, Move, Order, Starved},
    smallest_first::SmallestFirst,
    spare_waiters::SpareWaiters,
    tenant_fair::TenantFair,
};
use super::{document::InForce, put_out, unplaced::Turn, InProcess};
#[cfg(feature = "follower")]
use crate::tracking::lease::ReleaseReason;
use crate::{
    document::spec::QueueOrder,
    engine::{
        framework::admission::{
            booked::Measure,
            put_out::{Carried, PutOut},
            BandEntries, BandTerms, FirstPass, LoadLimits, Part, TicketEnd, DECODES,
        },
        view::Phase,
    },
    store::{membership, GatewayId},
    tracking::lease::{LeaseId, DISPATCH_TTL},
};

#[cfg(feature = "follower")]
mod asked;
mod best_fit;
mod charged_here;
mod first_fit;
mod found;
mod order;
mod room;
mod smallest_first;
mod spare_waiters;
mod tenant_fair;
#[cfg(feature = "follower")]
pub(in crate::engine::in_process) use asked::Again;

// Each order type agrees with the entries on whether it gives every turn of its band.
const _: () = assert!(FirstFit::EVERY_TURN == BandTerms::every_turn(QueueOrder::FirstFit));
const _: () = assert!(BestFit::EVERY_TURN == BandTerms::every_turn(QueueOrder::BestFit));
const _: () =
    assert!(SmallestFirst::EVERY_TURN == BandTerms::every_turn(QueueOrder::SmallestFirst));
const _: () = assert!(TenantFair::EVERY_TURN == BandTerms::every_turn(QueueOrder::TenantFair));

/// One admission's load limits for one model under one spec, and that spec's queue terms
/// for the admission.
pub(crate) trait Room {
    /// Whether the admission queues `band`.
    fn holds(&self, band: i32) -> bool;
    /// Takes a turn where each pool has room beyond the turns out. The band determines
    /// reserves and whether `part` must fit a worker. A starved ticket takes neither
    /// test (`None`), even when a queue covers `i32::MAX`.
    fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool;
    /// Whether [`Self::book`] would succeed now. Writes nothing. No default: a default `false`
    /// would silently turn `first-fit` into `fifo`.
    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool;
    /// The tightest limit for a request of `band`, measured on workers with room.
    /// Writes nothing. No default, like [`Self::candidate`].
    fn measure(&self, band: i32) -> Measure;
    /// Whether an arrival of `band` passes now: a worker of each pool has room beyond the
    /// turns out. It takes no turn. Before the first host count it can spend the one pass.
    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool;
    /// Ends a turn taken by [`Self::book`].
    fn unbook(&self, part: Part, pools: u8);
    /// Keeps the latch and room capacity closed across an unobservable
    /// `sent.in_flight` turn release until the post-unbook refresh completes.
    /// Returns `true` when paired [`Self::end_unbook_hold`] must run.
    fn begin_unbook_hold(&self) -> bool {
        false
    }
    /// Releases a hold taken by [`Self::begin_unbook_hold`].
    fn end_unbook_hold(&self) {}
    /// Invalidates cached unobservable capacity on unwind so admission stays
    /// closed until a subsequent full recheck or restate succeeds.
    fn mark_unobservable_stale(&self) {}
    /// Whether an unobservable `sent.in_flight` unbook hold or stale refresh
    /// currently keeps admission closed.
    fn unbooking_closed(&self) -> bool {
        false
    }
    /// Whether a pool of the load limits has no worker at all.
    fn unstaffed(&self) -> bool;
    /// Whether a pool has no worker list (dropped, or never asked for) and no request has
    /// asked for one since. Reading clears it; the next pass of the load limits sets it again
    /// while it holds.
    fn unlisted(&self) -> bool;
    /// A number no other room of the process has: a turn records its room by it.
    fn number(&self) -> u64;
    /// Sets whether a ticket waits: the flag a held-band request reads first
    /// ([`LoadLimits::open`]).
    fn waits(&self, any: bool);
    /// The admission's timeout, cap and retry range.
    fn terms(&self) -> Terms;
    /// The admission's per-band queue entries: a band's own timeout, cap and starvation age.
    /// Empty where the spec's queues give none.
    fn entries(&self) -> &BandEntries {
        &BandEntries::NONE
    }
    /// Counts one ticket of a request of `band` that ended by `end` after waiting `waited`.
    fn ended(&self, band: i32, end: TicketEnd, waited: Duration);
    /// Evicts ("puts out") one placed request for an arrival of `band` that takes a ticket,
    /// whose `part` books `pools`; returns whether one was evicted. Only under an entry that
    /// gives `band` that right. No default, like [`Self::candidate`].
    fn put_out(&self, part: Part, pools: u8, band: i32) -> bool;
    /// [`Self::put_out`] distinguishing a deferred decision while an
    /// unobservable `sent.in_flight` unbook hold or stale refresh is active.
    fn put_out_checked(&self, part: Part, pools: u8, band: i32) -> PutOut {
        if self.put_out(part, pools, band) {
            PutOut::Evicted(0)
        } else {
            PutOut::None
        }
    }
    /// Read without the file's lock after an arrival of `band` was filed ([`Tickets::sought`]):
    /// whether its request may be listed for eviction when it takes its turn up, and whether a
    /// listed request exists that it may evict. No default.
    fn sought(&self, band: i32) -> (bool, bool);
    /// A request of `band` takes its turn up with `part` booked on `pools` of this room. A room
    /// that lists placed requests for eviction lists it if its host waits for it, keeping
    /// `carried` for a put-back: the ask's seed, the ticket's wait, and the count the ticket kept
    /// of the request's first call.
    fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried);
    /// These load limits, if capacity freed by an evicted request is still owed to the order:
    /// no ticket took it when the request ended ([`Tickets::handed`]). Each call consumes one
    /// owed room. No default.
    fn owing(&self) -> Option<&LoadLimits>;
}

impl<P: Deref<Target: Room>> Room for P {
    fn holds(&self, band: i32) -> bool {
        (**self).holds(band)
    }

    fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        (**self).book(part, pools, band)
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        (**self).candidate(part, pools, band)
    }

    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
        (**self).arrives(part, pools, band)
    }

    fn measure(&self, band: i32) -> Measure {
        (**self).measure(band)
    }

    fn unbook(&self, part: Part, pools: u8) {
        (**self).unbook(part, pools);
    }

    fn begin_unbook_hold(&self) -> bool {
        (**self).begin_unbook_hold()
    }

    fn end_unbook_hold(&self) {
        (**self).end_unbook_hold();
    }

    fn mark_unobservable_stale(&self) {
        (**self).mark_unobservable_stale();
    }

    fn unbooking_closed(&self) -> bool {
        (**self).unbooking_closed()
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

    fn put_out_checked(&self, part: Part, pools: u8, band: i32) -> PutOut {
        (**self).put_out_checked(part, pools, band)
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

/// The capacity an evicted request freed, offered to its order ([`Tickets::handed`]): the
/// load limits, for one turn. The first ticket the order's rule grants takes it; every later
/// one is refused.
struct Handed<'r> {
    room: &'r LoadLimits,
    /// Whether the one turn is still available.
    left: Cell<bool>,
}

impl Room for Handed<'_> {
    fn holds(&self, band: i32) -> bool {
        self.room.holds(band)
    }

    fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        let booked = self.left.get() && Room::book(self.room, part, pools, band);
        if booked {
            self.left.set(false);
        }
        booked
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        self.left.get() && Room::candidate(self.room, part, pools, band)
    }

    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
        self.left.get() && Room::arrives(self.room, part, pools, band)
    }

    fn measure(&self, band: i32) -> Measure {
        Room::measure(self.room, band)
    }

    fn unbook(&self, part: Part, pools: u8) {
        Room::unbook(self.room, part, pools);
    }

    fn begin_unbook_hold(&self) -> bool {
        Room::begin_unbook_hold(self.room)
    }

    fn end_unbook_hold(&self) {
        Room::end_unbook_hold(self.room);
    }

    fn mark_unobservable_stale(&self) {
        Room::mark_unobservable_stale(self.room);
    }

    fn unbooking_closed(&self) -> bool {
        Room::unbooking_closed(self.room)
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

    /// Never asked: this room exists for one pass of an order.
    fn put_out(&self, _: Part, _: u8, _: i32) -> bool {
        false
    }

    fn sought(&self, _: i32) -> (bool, bool) {
        (false, false)
    }

    fn took_turn(&self, _: Part, _: u8, _: i32, _: Carried) {}

    /// `None`: this room already is the owed capacity.
    fn owing(&self) -> Option<&LoadLimits> {
        None
    }
}

/// The spec in force, as the file asks it for rooms.
pub(crate) trait Rooms {
    type Room<'a>: Room
    where
        Self: 'a;

    /// The room of `admission` for `model` on `pools`. `None` if the admission left the spec,
    /// the model's bindings no longer name it, or it no longer enforces.
    fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<Self::Room<'a>>;
    /// Rechecks any unobservable `sent.in_flight` workers of `room` ahead of
    /// granting turns so stale capacity cannot be handed out and any clearing
    /// transition is immediately consumed by the following wake pass.
    fn refresh_unobservable(&self, _room: &Self::Room<'_>) {}
    /// [`Self::refresh_unobservable`] for a [`LoadLimits`] reference already in hand.
    fn refresh_unobservable_limits(&self, _room: &LoadLimits) {}

    /// The spec's number; a later spec's is higher. A spec held for a profile a request names
    /// reports the number of the spec it is held beside.
    fn number(&self) -> u64;

    /// Counts the end of a ticket of `admission`'s `band` that this spec no longer queues. The
    /// count goes to the name if an admission of that name is in the spec, in either mode, so
    /// its counts survive a switch to `count-only`. A name that left the spec counts nothing.
    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration);
}

/// An admission's queue terms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Terms {
    /// The longest a ticket waits (`timeout_ms`).
    pub queue_timeout: Duration,
    /// The most tickets the admission holds in one host.
    pub queue_size: u16,
    /// The range a refusal's retry hint is drawn from (`retry_after_s`).
    pub retry_after: (u16, u16),
}

impl Terms {
    /// A retry hint drawn from the range by the request's seed, so requests refused together
    /// come back apart.
    pub(crate) fn hint(&self, seed: u64) -> u16 {
        let (min, max) = self.retry_after;
        let span = u64::from(max.saturating_sub(min)) + 1;
        min.saturating_add(u16::try_from(seed % span).unwrap_or(0))
    }
}

/// A held-band request, as its decision states it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Asked<'a> {
    /// The admission its binding names.
    pub admission: &'a str,
    pub model: &'a str,
    /// The number its request states; its ticket is filed under its queue's.
    pub band: i32,
    /// What it books on a load limit: one request and its prompt's tokens.
    pub part: Part,
    /// The pools it books: one, or a prefill/decode pair's two.
    pub pools: u8,
    pub seed: u64,
    /// Its tenant's fingerprint
    /// ([`RequestFacts::tenant`](crate::engine::view::RequestFacts::tenant)), zero for none.
    /// Under `tenant-fair` its ticket joins this tenant's line ([`File::lines_up`]).
    pub tenant: u64,
    /// The ticket number the request carries, if any.
    pub ticket: Option<u64>,
    /// For a request that hands a ticket back: the wait it was given with that ticket. A ticket
    /// it takes again waits at most this long from its own issue. `None` without a ticket.
    /// The file's own filing of a put-back states the wait left to it ([`Tickets::put_back`]).
    pub wait_left: Option<Duration>,
    /// The prefix new ticket numbers are minted under ([`number`]): the bit of a host's own
    /// ids ([`LeaseId::OWN`]) in a host's own process, or a controller's term in the upper half.
    /// The file's own filing of a put-back states a word of its own ([`PUT_BACK`]).
    pub minted_under: u64,
    /// Whether the request's host can hold requests: false for a gateway whose session takes
    /// no tickets. If not, a request that would take a ticket is refused as at the cap.
    pub holds: bool,
    /// The gateway that asks; in a host's own process, its one local principal. A ticket is its
    /// gateway's: no other gateway's request passes on it or gives it up.
    pub gateway: GatewayId,
    /// The prompt's leading blocks a worker held when the request's call took its estimate
    /// ([`RequestFacts::held_blocks`](crate::engine::view::RequestFacts::held_blocks)); zero
    /// without an estimate. A ticket keeps it for the ask at its turn ([`Tickets::held_blocks`]).
    pub held_blocks: u16,
}

/// The number of the `issued`-th ticket minted under `word`. Under a host's own word the
/// count fills the bits below it, from 1: a new arrival's number bears [`ARRIVED`] over it, and
/// a put-back's does not ([`PUT_BACK`]). Under a controller's term, in the upper half as in
/// a lease id ([`LeaseId::MINTED_UNDER`]), the count starts at `base` ([`File::base`]) and
/// wraps in the lower half, so a term mints 2^32 numbers before one repeats. Terms start at
/// 1, so no number is 0.
const fn number(word: u64, issued: u64, base: u64) -> u64 {
    if word == LeaseId::OWN {
        word | ARRIVED | issued
    } else if word == PUT_BACK {
        LeaseId::OWN | issued
    } else {
        word | (base.wrapping_add(issued) & COUNT)
    }
}

/// The mask of the count half under a controller's term.
const COUNT: u64 = (1 << LeaseId::MINTED_UNDER) - 1;

/// A bit below [`LeaseId::OWN`], set on a number a host under a controller mints itself:
/// the ticket of a request whose first ask got no answer. The engine's own file counts
/// below it.
pub(super) const UNANSWERED: u64 = 1 << 62;

/// The bit, under [`UNANSWERED`], of a number the engine's own file mints for a new arrival of
/// a host's own process. A put-back's number bears a host's own bit and not this one, so it
/// sorts ahead of every arrival's ticket of its queue, and the earlier of two put-backs first.
const ARRIVED: u64 = 1 << 61;

/// The word the file's own filing of a put-back states in place of a host's bit or a
/// controller's term ([`Asked::minted_under`]): no host states it, and no term is so low.
const PUT_BACK: u64 = 1;

/// What a put-back's ticket states in place of the spec that charged its request
/// ([`Tickets::local_charged`]) where a good end trued the charge up before the filing
/// ([`Tickets::trued`]). No spec bears the number, and the limits' step makes the turn no word
/// of a charge, so the second run settles nothing.
pub(crate) const TRUED_UP: u64 = u64::MAX;

/// Whether `id` is a put-back's number: a host's own id the engine's file minted with no
/// [`ARRIVED`] ([`PUT_BACK`]). No ticket of its queue passes it ([`File::chosen`]), and its
/// request is listed no more ([`Tickets::applied`]). The number says so from the filing, under
/// the lock that files it, so no pass on another thread sees it as any other ticket.
const fn put_back(id: u64) -> bool {
    id & (LeaseId::OWN | UNANSWERED | ARRIVED) == LeaseId::OWN
}

/// Whether `id` is a number a host minted itself ([`UNANSWERED`]). The engine's own file
/// never issued it, and the host counted the request as held when it minted it.
pub(super) const fn unanswered(id: u64) -> bool {
    let both = LeaseId::OWN | UNANSWERED;
    id & both == both
}

/// Whether `id` was issued by the engine's own file: a host's own id without
/// [`UNANSWERED`]. The engine's own admission step ends such a ticket at its turn; nothing
/// in the file of a controller's tickets does.
#[cfg(feature = "follower")]
pub(super) const fn engines(id: u64) -> bool {
    let both = LeaseId::OWN | UNANSWERED;
    id & both == LeaseId::OWN
}

/// Whether `id` was minted under an older term than `word`, a controller's. Never for a
/// host's own word; a number with the [`LeaseId::OWN`] bit is above every term.
const fn of_an_older_term(id: u64, word: u64) -> bool {
    word & LeaseId::OWN == 0 && id >> LeaseId::MINTED_UNDER != 0 && id < word
}

/// The file's answer to a held-band request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admitted {
    /// A request that is no new arrival is decided: at its ticket's turn, or under an older
    /// spec. `booked` is what is booked for it, the part its turn booked whatever size the
    /// request states now; the caller releases it.
    Passed {
        /// The booked part and its pools; `None` if nothing is booked.
        booked: Option<(Part, u8)>,
    },
    /// A new arrival is decided: it states no ticket, or one that is not its own here. `booked`
    /// is its own part; the caller releases it, and counts it as an arrival unless the stated
    /// ticket is one its host minted ([`unanswered`]) or this replica counted it held already
    /// (`returned`).
    Arrived {
        /// The booked part and its pools; `None` at a pool with no worker.
        booked: Option<(Part, u8)>,
        /// Whether the request had a ticket here that a take of the lead dropped, its end still
        /// owed ([`Paid::owed`]).
        returned: bool,
        /// Whether the request may be offered for eviction: it states no ticket, or one a take of
        /// the lead dropped here whose turn never came starved ([`Paid::starved`]).
        listable: bool,
    },
    /// The request takes a ticket.
    Held {
        id: u64,
        /// The wait left to it, in microseconds.
        max_wait_micros: u32,
        /// Whether this ask filed the ticket: a new arrival's, under a new number or one an older
        /// leader minted. The caller counts a held request by it. `false` when the request's own
        /// waiting ticket is answered again, or when a take of the lead dropped its ticket here
        /// with its end owed ([`Paid::owed`]): it was counted then.
        filed: bool,
    },
    /// Refused: the admission's cap or the cap of the band's entry is reached.
    Full {
        retry_after_secs: u16,
        /// Whether the band entry's cap refused alone, with room in the admission's, and the host
        /// holds requests. Counted apart
        /// ([`Judged::BandFull`](crate::engine::framework::admission::Judged::BandFull)).
        band_alone: bool,
        /// As [`Self::Arrived`]'s.
        returned: bool,
    },
    /// The step is closed.
    Closed {
        /// The refusal's retry hint.
        retry_after_secs: u16,
        /// As [`Self::Arrived`]'s.
        returned: bool,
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
    /// in force: its caller asks again under the document in force, until
    /// an ask is taken.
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

/// Waiter state: the turn came.
const NOW: u32 = 1;
/// Waiter state: the close ended the wait; the retry hint is stored above the low byte.
const CLOSED: u32 = 2;

/// What a ticket's host waits on.
#[derive(Debug)]
pub(crate) struct Waiter {
    /// 0 while the ticket waits, then how its wait ended: [`NOW`], or [`CLOSED`] with the retry
    /// hint above its low byte.
    end: AtomicU32,
    wake: Notify,
    /// When the ticket's timeout passes.
    deadline: Instant,
    /// The request's seed and the ticket's terms, for the retry hint of a ticket that left the
    /// file.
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
        // A notification sent before the host's first poll keeps its permit.
        self.wake.notify_one();
    }

    /// A host's wait read the ticket's turn ([`Self::taken`]).
    fn take(&self) {
        self.taken.store(true, Ordering::Release);
    }

    /// The controller that issued the ticket granted its turn. `false` if the wait had already
    /// ended: this waiter takes no turn, and the earlier end is kept.
    #[cfg(feature = "follower")]
    pub(crate) fn turned(&self) -> bool {
        let waited = self
            .end
            .compare_exchange(0, NOW, Ordering::AcqRel, Ordering::Acquire);
        if waited.is_ok() {
            // A notification sent before the host's first poll keeps its permit.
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

    /// A retry hint from the terms the ticket was issued under, for when the file no longer
    /// holds the ticket.
    pub(crate) fn hint(&self) -> u16 {
        self.terms.hint(self.seed)
    }

    /// Resolves at the turn, the close or the timeout. Arms a timer on the runtime it is
    /// polled in.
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

/// The sort key of a listed turn: when it came, then band (highest first), then ticket
/// number. The list reads in the order the turns came, ties in queue order.
type Place = (Instant, Reverse<i32>, u64);

/// One gateway's granted turns, until its controller session takes them, and the
/// notification that session waits on. A local request waits on its [`Waiter`] and is
/// listed nowhere. A ticket that leaves the file leaves the list ([`Self::left`]), so the
/// list never holds more than the file.
///
/// The same notification covers a second list: the leases of this gateway's requests that
/// an arrival chose to evict ([`Self::name`]).
#[derive(Debug, Default)]
pub(crate) struct Turned {
    tickets: Mutex<BTreeSet<Place>>,
    /// The leases named for eviction, in order, until the session takes them
    /// ([`Self::take_named`]); at most [`NAMED_MOST`].
    #[cfg(feature = "controller")]
    named: Mutex<Vec<u64>>,
    /// Whether `named` holds a lease: written under its lock, read without one
    /// ([`Self::take_named`]).
    #[cfg(feature = "controller")]
    any_named: AtomicBool,
    wake: Notify,
}

/// The most leases waiting named for one session ([`Turned::name`]). A lease named past
/// this reaches nobody: its request runs on, and the arrival waits on its ticket.
#[cfg(feature = "controller")]
const NAMED_MOST: usize = 1_024;

impl Turned {
    /// Lists the granted ticket at `place`.
    fn list(&self, place: Place) {
        self.tickets.lock().insert(place);
        // A notification while no session waits keeps its permit.
        self.wake.notify_one();
    }

    /// Lists `lease` for eviction and notifies; returns whether it was listed. A list that
    /// holds [`NAMED_MOST`] leases takes no more.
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

    /// Takes the named leases, in order. Most wakes are for turns, so with nothing named this
    /// reads one atomic and takes no lock. A lease named after that read notifies again
    /// ([`Self::name`]), so the next wake takes it.
    #[cfg(feature = "controller")]
    pub(crate) fn take_named(&self) -> Vec<u64> {
        if !self.any_named.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut named = self.named.lock();
        self.any_named.store(false, Ordering::Release);
        std::mem::take(&mut *named)
    }

    /// Resolves when the list is told (notified): a turn listed, a lease named, or
    /// [`Self::again`].
    #[cfg(any(test, feature = "controller"))]
    pub(crate) async fn told(&self) {
        self.wake.notified().await;
    }

    /// Takes the listed turns in order, unless `handed_on` says a newer session owns the list:
    /// then `None`, and the list stays. `handed_on` is checked under the list's lock, which a
    /// starting session takes to relist the granted turns ([`Tickets::turned_of`]), so a
    /// replaced session takes nothing the newer one listed. What it took before is relisted
    /// there while the ticket stays granted.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn take_unless(&self, handed_on: impl FnOnce() -> bool) -> Option<Vec<u64>> {
        let mut listed = self.tickets.lock();
        if handed_on() {
            return None;
        }
        let taken = std::mem::take(&mut *listed);
        Some(taken.into_iter().map(|(.., id)| id).collect())
    }

    /// Adds each turn of `standing` (the granted turns) that is not listed, and notifies if
    /// the list is not empty. For a starting session ([`Tickets::turned_of`]): a turn missing
    /// from the list was taken by an earlier session.
    #[cfg(any(test, feature = "controller"))]
    fn also(&self, standing: impl IntoIterator<Item = Place>) {
        let mut listed = self.tickets.lock();
        listed.extend(standing);
        if !listed.is_empty() {
            self.wake.notify_one();
        }
    }

    /// Removes the turn at `place`: its ticket left the file.
    fn left(&self, place: Place) -> bool {
        self.tickets.lock().remove(&place)
    }

    /// Notifies again. A replaced session woken by it takes nothing; the newer session takes
    /// the list.
    #[cfg(feature = "controller")]
    pub(crate) fn again(&self) {
        self.wake.notify_one();
    }
}

/// What a granted turn booked on its room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnBooked {
    None,
    /// Booked against the ticket's band on room `u64`.
    Band(u64),
    /// Booked starved against the whole limit (including reserved headroom) on room `u64`.
    Aged(u64),
}

impl TurnBooked {
    #[inline(always)]
    const fn room(self) -> Option<u64> {
        match self {
            Self::Band(room) | Self::Aged(room) => Some(room),
            Self::None => None,
        }
    }

    #[inline(always)]
    const fn aged_room(self) -> Option<u64> {
        match self {
            Self::Aged(room) => Some(room),
            Self::None | Self::Band(_) => None,
        }
    }

    #[inline(always)]
    const fn is_aged(self) -> bool {
        matches!(self, Self::Aged(_))
    }
}

/// The state of a ticket on file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stands {
    /// Waiting in its order.
    Waiting,
    /// Woken to lend a pool's worker list while keeping its place in its order.
    Asked(Instant),
    /// Granted at the instant. If the turn booked, the room it booked on and whether that
    /// booking came starved ([`TurnBooked`]): the booking is handed to its request or released
    /// on that room only.
    Turned(Instant, TurnBooked),
    /// Ended by the close; the host sees it at its wait.
    Closed,
}

impl Stands {
    #[inline(always)]
    const fn in_order(self) -> bool {
        matches!(self, Self::Waiting | Self::Asked(_))
    }
}

/// What a ticket's end still has to count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Counts {
    /// Its end, as it comes.
    End,
    /// Its end, with a turn counted as aged ([`TicketEnd::Aged`]): the turn came to it
    /// starved ([`File::starved`]).
    Aged,
    /// Nothing: its end was already counted, at the close or when a later spec stopped
    /// queueing it.
    Nothing,
    /// Its end, as it comes, and its room is told when its request takes the turn up with its
    /// part booked there ([`Room::took_turn`]), so the request can be listed for eviction. Set
    /// after a filing under entries that may evict ([`Tickets::sought`]) or by a later spec
    /// ([`Tickets::applied`]). A starved turn replaces it with [`Self::Aged`] and tells the room
    /// nothing.
    Listed,
}

impl Counts {
    /// `end`, with a turn counted as aged if the turn came starved ([`Self::Aged`]).
    fn end_as(self, end: TicketEnd) -> TicketEnd {
        if self == Self::Aged && end == TicketEnd::Turn {
            TicketEnd::Aged
        } else {
            end
        }
    }
}

/// Preemption attempt state of a waiting ticket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seek {
    /// Not yet checked for eviction (or not eligible).
    Idle,
    /// An arrival or deferred recheck holds the exclusive right to attempt one
    /// eviction for this ticket outside the file lock.
    Claimed,
    /// The ticket's eviction check hit an active unobservable `sent.in_flight`
    /// unbook hold or stale refresh and awaits recheck once the refresh clears.
    Deferred,
}

/// A candidate deferred preemption check collected under [`File`] without
/// consuming [`Seek::Deferred`]; each entry is revalidated and claimed under
/// [`File`] immediately before executing outside the file lock.
pub(super) struct DeferredSeek<R>(u64, u64, R);

#[derive(Debug)]
struct Ticket {
    admission: Arc<str>,
    model: Arc<str>,
    /// The band it is filed under: its queue's own priority, by the
    /// document applied last. Its key bears it.
    band: i32,
    /// The band its request stated ([`Asked::band`]): what is counted by.
    stated: i32,
    part: Part,
    pools: u8,
    /// The gateway whose request holds it ([`Asked::gateway`]).
    gateway: GatewayId,
    stands: Stands,
    /// When it was issued: its wait runs from here. A filing may raise it to keep issue order
    /// along the band ([`File::files_by_size`]).
    issued: Instant,
    /// The number of the spec it was issued under ([`Rooms::number`]), whose limits charged its
    /// request.
    under: u64,
    /// The word of the ask that filed it ([`Asked::minted_under`]): under a controller, the term
    /// whose counters charged its request, though its number may be an older leader's. None
    /// where the ask found its request charged under another spec or term ([`found`]).
    filed_under: u64,
    /// What its end still counts. One byte: a larger record grows every entry of the file's
    /// map, so the rings keep each ticket's tenant instead ([`tenant_fair::Rings`]).
    counts: Counts,
    /// Whether its request's turn came starved, here or before a take of the lead dropped its
    /// ticket: never listed for eviction, whatever its end still counts.
    starved: bool,
    /// Whether this ticket has sought, or deferred seeking, a lower-band
    /// request to evict.
    seek: Seek,
    /// [`Asked::held_blocks`] at issue, read back by [`Tickets::held_blocks`].
    held_blocks: u16,
    /// The tokens the limits charged its request as cached when the ticket was issued
    /// ([`Tickets::charged_cached`]); 0 without an estimate. A put-back's ticket keeps its request's first
    /// charge where that run ended good with no count before the filing. Read at the turn
    /// ([`Tickets::local_charged`]).
    charged_cached: u32,
    waiter: Arc<Waiter>,
}

impl Ticket {
    fn ask(&mut self, now: Instant) {
        self.stands = Stands::Asked(now);
        self.waiter.end(NOW);
    }

    fn turn(&mut self, now: Instant, booked: TurnBooked) {
        self.stands = Stands::Turned(now, booked);
        self.waiter.end(NOW);
    }

    /// `end`, with a turn counted as aged if the turn came to it starved ([`Counts::Aged`]).
    fn counted_as(&self, end: TicketEnd) -> TicketEnd {
        self.counts.end_as(end)
    }

    /// Lists its request for eviction where `listed` ([`Counts::Listed`]), or unlists it, unless
    /// its turn came starved. For a ticket whose end counts as it comes.
    fn listed(&mut self, listed: bool) {
        self.counts = if listed && !self.starved {
            Counts::Listed
        } else {
            Counts::End
        };
    }

    /// From when the sweep counts the ticket's age ([`DISPATCH_TTL`]): its turn, or the end of
    /// its wait.
    fn stale_since(&self) -> Instant {
        match self.stands {
            Stands::Turned(at, _) => at,
            Stands::Asked(at) => at.min(self.waiter.deadline),
            Stands::Waiting | Stands::Closed => self.waiter.deadline,
        }
    }

    /// How long it waited: until `until`, or until its turn if it had one.
    fn waited(&self, until: Instant) -> Duration {
        let until = match self.stands {
            Stands::Turned(at, _) => at,
            Stands::Waiting | Stands::Asked(_) | Stands::Closed => until,
        };
        until.saturating_duration_since(self.issued)
    }

    /// Counts `end` on `room`, after the wait that ended at `until`. Only [`Counts::End`] is
    /// handled here; any other goes to [`Self::ended_else`].
    fn ended(&self, room: &(impl Room + ?Sized), end: TicketEnd, until: Instant) {
        if self.counts == Counts::End {
            room.ended(self.stated, end, self.waited(until));
        } else {
            self.ended_else(room, end, until);
        }
    }

    /// [`Self::ended`] for a ticket not in [`Counts::End`]: nothing for [`Counts::Nothing`], a
    /// turn as aged for [`Counts::Aged`], the end as it comes for [`Counts::Listed`]. Out of
    /// line to keep the common path small.
    #[cold]
    #[inline(never)]
    fn ended_else(&self, room: &(impl Room + ?Sized), end: TicketEnd, until: Instant) {
        if self.counts == Counts::Aged {
            room.ended(self.stated, self.counted_as(end), self.waited(until));
        } else if self.counts == Counts::Listed {
            room.ended(self.stated, end, self.waited(until));
        }
    }

    /// [`Self::ended`] for the turn the ticket's own request takes up with its part booked on
    /// `room`; `seed` is the ask's. Any ticket not in [`Counts::End`] goes to
    /// [`Self::taken_up_else`].
    fn taken_up(&self, room: &(impl Room + ?Sized), until: Instant, seed: u64) {
        if self.counts == Counts::End {
            room.ended(self.stated, TicketEnd::Turn, self.waited(until));
        } else {
            self.taken_up_else(room, until, seed);
        }
    }

    /// [`Self::taken_up`] for a ticket not in [`Counts::End`]. A [`Counts::Listed`] ticket also
    /// tells its room ([`Room::took_turn`]), with what the listing keeps for a put-back
    /// ([`Carried`]). Only from here: a turn taken up with nothing booked tells nothing, since
    /// evicting that request would free nothing. A put-back's ticket is never listed
    /// ([`Tickets::applied`]).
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
            room.took_turn(self.part, self.pools, self.stated, carried);
        }
    }

    /// Where ticket `id` is listed for its gateway's session ([`Turned`]); `None` until woken.
    fn place(&self, id: u64) -> Option<Place> {
        match self.stands {
            Stands::Turned(at, _) | Stands::Asked(at) => Some((at, Reverse(self.band), id)),
            Stands::Waiting | Stands::Closed => None,
        }
    }
}

/// One admission's waiting tickets.
#[derive(Debug, Default)]
struct Held {
    /// How many wait, over every model: what the cap bounds.
    waiting: u32,
    /// Each model's order: higher band first, then lower number.
    orders: FxHashMap<Arc<str>, Order>,
}

/// What an admission's band entries say of the next ticket of a band ([`Held::of_entry`]).
#[derive(Clone, Copy, Debug)]
enum OfEntry {
    /// No entry names the band: the admission's own terms apply.
    Unnamed,
    /// The entry has room: the ticket waits at most this many milliseconds
    /// (`queue_timeout_ms`).
    Waits(u32),
    /// The entry holds its `queue_size` of waiting tickets.
    Full,
}

impl Held {
    /// What the entry `own` says of the next ticket of its bands, given the admission's
    /// waiting tickets.
    ///
    /// An entry's cap counts the tickets of its bands over every model. They are counted from
    /// the orders, and the file keeps no count of them: an entry's bands are one run of each
    /// order, and counting stops at the cap. Nothing is counted while fewer tickets wait in all.
    /// So the deciding spec's entries count every ticket on file by its band, whichever spec
    /// filed it, and a later spec that maps bands to other entries removes no ticket.
    ///
    /// `own` is the entry that names the request's number: the ask finds it with its queue in
    /// one walk ([`BandEntries::of_band`]). Out of line: a spec of one plain queue never calls
    /// it ([`BandEntries::plain`]).
    #[cold]
    #[inline(never)]
    fn of_entry(held: Option<&Self>, own: Option<&BandTerms>) -> OfEntry {
        let Some(own) = own else {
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
    first: FirstPass,
    /// Set at the close: no ticket is issued after it.
    closed: bool,
    /// The number of the spec in force: the latest the file saw applied
    /// ([`Tickets::applied`]), or the engine's first ([`Tickets::under`]). Orders are woken only
    /// on its rooms, and a call lent an older spec takes no granted ticket off the file.
    under: u64,
    /// How many tickets this file issued; each new number's count derives from it
    /// ([`number`]).
    issued: u64,
    /// The ticket counter's random start under a controller's term ([`Tickets::under`]), below
    /// 2^31. The first 2^31 numbers of a file are in issue order.
    base: u64,
    tickets: FxHashMap<u64, Ticket>,
    /// The waiting tickets, by admission.
    held: FxHashMap<Arc<str>, Held>,
    /// The granted turns per gateway, for its controller session ([`Turned`]).
    turned: FxHashMap<GatewayId, Arc<Turned>>,
    spare_waiters: SpareWaiters,
    /// The charges of the tickets the takes of the lead dropped.
    charged_here: ChargedHere,
    /// The controller's word of the last take of the lead ([`Asked::minted_under`]): a decision
    /// of an older term files no ticket.
    led: u64,
}

impl File {
    /// Gives turns from the head of `admission`'s order for `model` while each head books on
    /// `room`.
    ///
    /// - Over a pool with no worker every ticket gets its turn with nothing booked: its
    ///   request is shed.
    /// - Where a pool has no worker list ([`Room::unlisted`]), one waiting ticket is woken while
    ///   keeping its place in the order, so its request lends the list and is judged against it.
    /// - With `ages` ([`BandEntries::ages`]) and turns that book, starved tickets go first
    ///   ([`Self::starved`]), and the non-`fifo` orders run their passes there. If that pass
    ///   gave out the order's every turn, this returns at once ([`Self::turns_ahead`]). The
    ///   caller reads `ages` from its room's concrete type: read here it is a dynamic call per
    ///   turn.
    /// - An order that also keeps tickets by size goes through [`Self::turns_by_size`].
    /// - `lent` is the number of the spec that lends `room`. Nothing happens unless it is the
    ///   spec in force ([`Self::under`]): a booking on an older spec's room would book load
    ///   limits that are gone.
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
        Self::wake_order(
            &mut self.tickets,
            &mut self.turned,
            (order, &mut held.waiting),
            room,
            ages,
            now,
        );
    }

    fn wake_order(
        tickets: &mut FxHashMap<u64, Ticket>,
        told: &mut FxHashMap<GatewayId, Arc<Turned>>,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        ages: bool,
        now: Instant,
    ) {
        let unstaffed = room.unstaffed();
        let unlisted = !unstaffed && !order.is_empty() && room.unlisted();
        if unlisted {
            Self::ask_list(tickets, told, order, now);
            room.waits(!order.is_empty());
            return;
        }
        if ages && !unstaffed && !order.is_empty() {
            let waiting = (&mut *order, &mut *waiting);
            if Self::starved::<true>(tickets, told, waiting, room, now) {
                return;
            }
        }
        if order.keeps_by_size() {
            let waiting = (&mut *order, &mut *waiting);
            return Self::turns_by_size(tickets, told, waiting, room, unstaffed, now);
        }
        while let Some(&(_, id)) = order.first() {
            let mut filed = tickets.get_mut(&id);
            if let Some(ticket) = filed.as_deref_mut() {
                let booked = !unstaffed && room.book(ticket.part, ticket.pools, Some(ticket.band));
                if !unstaffed && !booked {
                    break;
                }
                let booked = if booked {
                    TurnBooked::Band(room.number())
                } else {
                    TurnBooked::None
                };
                Self::grant(told, ticket, id, now, booked);
            }
            // No ticket waits by size here: tested before the loop.
            order.leave_first_unsized(filed.as_deref());
            *waiting = waiting.saturating_sub(1);
        }
        room.waits(!order.is_empty());
    }

    /// Wakes the first waiting ticket in `order` to lend a worker list while keeping its place.
    #[cold]
    #[inline(never)]
    fn ask_list(
        tickets: &mut FxHashMap<u64, Ticket>,
        told: &mut FxHashMap<GatewayId, Arc<Turned>>,
        order: &Order,
        now: Instant,
    ) {
        for &(_, id) in order.range(..) {
            if let Some(ticket) = tickets.get_mut(&id) {
                if ticket.stands == Stands::Waiting {
                    ticket.ask(now);
                    Self::tell(told, ticket, id);
                    return;
                }
            }
        }
    }

    /// The loop of [`Self::wake`] for an order that also keeps tickets by size: each ticket
    /// leaves both orders ([`Order::leave_first`]). `waiting` is the order and its admission's
    /// waiting count.
    ///
    /// Under `smallest-first` these are only turns with nothing booked: every booked turn was
    /// given by [`Self::turns_ahead`]. Under a spec in force without `smallest-first` they book
    /// by arrival: a ticket a later spec's request filed by size can wait here until that spec
    /// is applied ([`Tickets::applied`]).
    ///
    /// Separate so that [`Self::wake`]'s own loop stays as it is for every other order.
    #[cold]
    #[inline(never)]
    fn turns_by_size(
        tickets: &mut FxHashMap<u64, Ticket>,
        told: &mut FxHashMap<GatewayId, Arc<Turned>>,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        unstaffed: bool,
        now: Instant,
    ) {
        while let Some(&(_, id)) = order.first() {
            let mut filed = tickets.get_mut(&id);
            if let Some(ticket) = filed.as_deref_mut() {
                let booked = !unstaffed && room.book(ticket.part, ticket.pools, Some(ticket.band));
                if !unstaffed && !booked {
                    break;
                }
                let booked = if booked {
                    TurnBooked::Band(room.number())
                } else {
                    TurnBooked::None
                };
                Self::grant(told, ticket, id, now, booked);
            }
            order.leave_first(filed.as_deref());
            *waiting = waiting.saturating_sub(1);
        }
        room.waits(!order.is_empty());
    }

    /// Gives the starved tickets of an order their turns ahead of the order, under entries that
    /// age ([`BandEntries::ageing`]). `waiting` is the order and its admission's waiting count.
    ///
    /// An entry's first ticket is starved once it waited the entry's `starvation_threshold_ms`
    /// since its issue in this file. Starved tickets are tried lowest band's entry first, each
    /// against the whole limit; one that books goes ahead of every higher band and counts as
    /// aged ([`Counts::Aged`]). The pass restarts after each turn, since the entry's next ticket
    /// may be starved too, and ends when none books. There is no timer: a ticket that starves
    /// between two events is tried at the next upkeep ([`Tickets::sweep`]).
    ///
    /// With `TURN` (from [`Self::wake`]): under entries whose orders all walk by arrival
    /// ([`BandEntries::walks`]) the whole pass goes to [`Self::fits_ahead`], which runs this
    /// one first. Under an order that gives every turn ([`BandEntries::every_turn`]) it goes on
    /// with [`Self::turns_ahead`], sets [`Room::waits`] and returns `true`: the caller then gives
    /// no turn by arrival. Otherwise it returns `false`. Without `TURN` (from
    /// [`Self::starved_ahead`] or [`Self::fits_ahead`]) it does neither; for an arrival, its
    /// ticket is filed next and its order may choose it then.
    ///
    /// Out of line: a spec whose entries do not age never calls it.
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
                // The order is highest band first, so its head answers for an entry whose
                // bands contain it or all lie above it (then no ticket of the entry waits).
                // Only under a higher band's head is the entry's run searched.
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
                // One compare of two instants, as the orders' passes do (`Starved`):
                // subtracting two instants is a call.
                let starved = Starved::of((band.0, now, threshold)).at(ticket.issued);
                if !starved || !room.book(ticket.part, ticket.pools, None) {
                    return false;
                }
                ticket.counts = Counts::Aged;
                ticket.starved = true;
                Self::grant(turned, ticket, id, now, TurnBooked::Aged(room.number()));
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

    /// [`Self::starved`] over the order of the arrival `asked`, before it books
    /// ([`Tickets::admit`]): a starved ticket that fits goes ahead of an arrival of any band.
    /// Only where `lent` is the spec in force, as in [`Self::wake`].
    ///
    /// Returns what the arrival reads after the pass: what `own`, its band's entry, says
    /// ([`Held::of_entry`]), whether the scheduler is full at `cap`, and the order's head.
    /// Returned here, since a second read in the arrival's own body outlined the file's two
    /// lookups there.
    #[cold]
    #[inline(never)]
    fn starved_ahead(
        &mut self,
        asked: &Asked<'_>,
        room: &dyn Room,
        (lent, cap): (u64, u16),
        now: Instant,
        own: Option<&BandTerms>,
    ) -> (OfEntry, bool, Option<(Reverse<i32>, u64)>) {
        let Some(held) = self.held.get_mut(asked.admission) else {
            return (Held::of_entry(None, own), false, None);
        };
        // One lookup of the order serves the pass and the read after it.
        let mut first = None;
        if let Some(order) = held.orders.get_mut(asked.model) {
            if lent == self.under {
                let waiting = (&mut *order, &mut held.waiting);
                Self::starved::<false>(&mut self.tickets, &mut self.turned, waiting, room, now);
            }
            first = order.first().copied();
        }
        let full = held.waiting >= u32::from(cap);
        (Held::of_entry(Some(&*held), own), full, first)
    }

    /// After the arrival's ticket `id` was filed under entries that may evict
    /// ([`Tickets::sought`]): its part, pools and stated band ([`Ticket::stated`]) if it should
    /// look for a request to evict. `listed` and `looks` come from [`Room::sought`]. With
    /// `listed` the ticket moves to [`Counts::Listed`].
    ///
    /// With `looks`, it looks only if its ticket still waits and heads its order (nothing of
    /// its band or a higher one ahead), and no entry's first ticket is starved: freed capacity
    /// would go to such a ticket first, so the arrival evicts nobody behind it.
    ///
    /// Only for a ticket of the spec in force ([`Ticket::under`]): across a push the keys are
    /// other queues'. Out of line: only an arrival that may evict calls it.
    #[cold]
    #[inline(never)]
    fn seeks(
        &mut self,
        id: u64,
        (listed, looks): (bool, bool),
        entries: &BandEntries,
        now: Instant,
    ) -> Option<(u64, (Part, u8, i32))> {
        let ticket = self.tickets.get_mut(&id)?;
        if listed && ticket.counts == Counts::End {
            ticket.listed(true);
        }
        if !looks {
            return None;
        }
        let (admission, model, band, part, pools, stated) = {
            let ticket = self.tickets.get(&id)?;
            if ticket.stands != Stands::Waiting
                || ticket.under != self.under
                || ticket.seek != Seek::Idle
            {
                return None;
            }
            (
                Arc::clone(&ticket.admission),
                Arc::clone(&ticket.model),
                ticket.band,
                ticket.part,
                ticket.pools,
                ticket.stated,
            )
        };
        let held = self.held.get(&admission)?;
        let order = held.orders.get(&model)?;
        if order.first() != Some(&(Reverse(band), id))
            || Self::order_has_starved(&self.tickets, order, entries, now)
        {
            return None;
        }
        if let Some(ticket) = self.tickets.get_mut(&id) {
            ticket.seek = Seek::Claimed;
        }
        Some((self.under, (part, pools, stated)))
    }

    /// Whether any ageing band entry in `order` has a starved head ticket.
    fn order_has_starved(
        tickets: &FxHashMap<u64, Ticket>,
        order: &Order,
        entries: &BandEntries,
        now: Instant,
    ) -> bool {
        entries.ageing().any(|entry| {
            let (lowest, highest) = entry.bands;
            let run = (Reverse(highest), u64::MIN)..=(Reverse(lowest), u64::MAX);
            let first = order.range(run).next();
            let first = first.and_then(|(_, id)| tickets.get(id));
            let threshold = Duration::from_millis(entry.starvation_threshold_ms.into());
            let starved = Starved::of((highest, now, threshold));
            first.is_some_and(|first| starved.at(first.issued))
        })
    }

    /// Whether ticket `id` is still waiting on file.
    fn still_waiting(&self, id: u64) -> bool {
        self.tickets
            .get(&id)
            .is_some_and(|ticket| ticket.stands == Stands::Waiting)
    }

    #[cold]
    #[inline(never)]
    fn defer_seek(&mut self, id: u64) -> bool {
        let Some(ticket) = self.tickets.get_mut(&id) else {
            return false;
        };
        if !ticket.stands.in_order() || ticket.seek != Seek::Claimed {
            return false;
        }
        ticket.seek = Seek::Deferred;
        true
    }

    /// Revalidates a [`Seek::Deferred`] ticket under the file lock and claims
    /// its one-shot preemption attempt immediately before executing outside the
    /// lock. Sets [`Seek::Claimed`] only when it returns `Some`. On every `None`
    /// the ticket keeps [`Seek::Deferred`] for a later wake to collect: when
    /// `room.unbooking_closed()` is still active, when the ticket is no longer
    /// waiting under `lent`, and when revalidation fails because it no longer
    /// leads its order, a starved ticket stands ahead, or nothing listed may be
    /// put out.
    #[cold]
    #[inline(never)]
    fn claim_deferred_seek(
        &mut self,
        id: u64,
        lent: u64,
        room: &dyn Room,
        now: Instant,
    ) -> Option<(Part, u8, i32)> {
        if lent != self.under {
            return None;
        }
        let (admission, model, band, part, pools, stated) = {
            let ticket = self.tickets.get(&id)?;
            if ticket.stands != Stands::Waiting
                || ticket.under != self.under
                || ticket.seek != Seek::Deferred
            {
                return None;
            }
            (
                Arc::clone(&ticket.admission),
                Arc::clone(&ticket.model),
                ticket.band,
                ticket.part,
                ticket.pools,
                ticket.stated,
            )
        };
        if room.unbooking_closed() {
            return None;
        }
        let eligible = room.sought(stated).1
            && self
                .held
                .get(&admission)
                .and_then(|held| held.orders.get(&model))
                .is_some_and(|order| {
                    order.first() == Some(&(Reverse(band), id))
                        && !Self::order_has_starved(&self.tickets, order, room.entries(), now)
                });
        if !eligible {
            return None;
        }
        if let Some(ticket) = self.tickets.get_mut(&id) {
            ticket.seek = Seek::Claimed;
        }
        Some((part, pools, stated))
    }

    /// Read-only inspection of whether `order`'s head has a [`Seek::Deferred`]
    /// attempt ready to be revalidated and claimed after the file lock drops.
    /// Does not mutate [`Ticket::seek`], so an unwind during a multi-order pass
    /// never consumes unattempted deferred seeks.
    #[cold]
    #[inline(never)]
    fn deferred_from_order(
        tickets: &FxHashMap<u64, Ticket>,
        order: &Order,
        room: &dyn Room,
        under: u64,
        now: Instant,
    ) -> Option<u64> {
        let &(_, id) = order.first()?;
        let ticket = tickets.get(&id)?;
        if ticket.seek != Seek::Deferred
            || ticket.stands != Stands::Waiting
            || ticket.under != under
            || room.unbooking_closed()
            || !room.sought(ticket.stated).1
            || Self::order_has_starved(tickets, order, room.entries(), now)
        {
            return None;
        }
        Some(id)
    }

    fn deferred_for(
        &self,
        admission: &str,
        model: &str,
        room: &dyn Room,
        lent: u64,
        now: Instant,
    ) -> Option<u64> {
        if lent != self.under {
            return None;
        }
        let held = self.held.get(admission)?;
        let order = held.orders.get(model)?;
        Self::deferred_from_order(&self.tickets, order, room, self.under, now)
    }

    /// The turns ahead of an order's own under entries whose orders walk by arrival
    /// ([`BandEntries::walks`]): the starved tickets ([`Self::starved`]), then the head while it
    /// fits, then, where the head does not fit, the tickets its band's order lets pass it
    /// ([`Self::chosen`]). `waiting` is the order and its admission's waiting count.
    ///
    /// The head goes first because a ticket that passes it books capacity the head is owed
    /// first; so bands stay strict. Every entry with such an order has a starvation threshold
    /// (the spec validator requires one). An order of one ticket runs no pass: the caller's
    /// loop tries that ticket by arrival.
    ///
    /// Out of line: an all-`fifo` spec never calls it.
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
            if !room.book(ticket.part, ticket.pools, Some(ticket.band)) {
                break;
            }
            Self::grant(turned, ticket, id, now, TurnBooked::Band(room.number()));
            order.leave_first(Some(ticket));
            *waiting = waiting.saturating_sub(1);
        }
        if order.len() > 1 {
            Self::chosen(tickets, turned, (order, waiting), room, now);
        }
    }

    /// Every turn of an order, when one of the spec's orders gives every turn of its bands
    /// ([`BandEntries::every_turn`]), after the starved tickets ([`Self::starved`]). `waiting` is
    /// the order and its admission's waiting count.
    ///
    /// A band whose order gives every turn ([`BandTerms::every_turn`]) runs its pass
    /// ([`Self::chosen`]) once, before any turn by arrival. Then its head tickets go by arrival
    /// while each fits; where one does not, no lower band goes. A band of any other order goes
    /// as in [`Self::fits_ahead`]: head tickets while each fits, then its pass. An order of one
    /// ticket runs no pass, and its ticket goes by arrival; `tenant-fair` keeps its pass, since
    /// its rings hear of a turn from the pass alone.
    ///
    /// The caller ([`Self::wake`]) gives no turn by arrival after this: it would retry a booking
    /// that failed here and, if a request ended in between, go into a lower band ahead of that
    /// band's pass.
    ///
    /// A put-back's ticket goes ahead of its queue's pass, by arrival ([`put_back`]): while one
    /// leads the order the band is not counted as passed, so the pass follows its turn in the
    /// same call. Where it does not fit, nobody of its queue goes.
    ///
    /// Out of line: a spec none of whose orders gives every turn never calls it.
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
        // The band whose pass already ran: once per band.
        let mut passed = None;
        while let Some(&(Reverse(band), id)) = order.first() {
            let by = entries.order_of(band).0;
            let every = BandTerms::every_turn(by);
            if every && passed != Some(band) && !put_back(id) {
                passed = Some(band);
                // One ticket: nothing to choose among, so it goes by arrival below.
                // `tenant-fair` keeps its pass: its rings hear of a turn from the pass alone.
                if order.len() > 1 || by == QueueOrder::TenantFair {
                    Self::chosen(tickets, turned, (&mut *order, &mut *waiting), room, now);
                    // The pass may have given the first ticket its turn.
                    continue;
                }
            }
            let Some(ticket) = tickets.get_mut(&id) else {
                // No record: the key leaves, as in the order's own loop.
                order.leave_first(None);
                *waiting = waiting.saturating_sub(1);
                continue;
            };
            if !room.book(ticket.part, ticket.pools, Some(ticket.band)) {
                if every {
                    return;
                }
                break;
            }
            Self::grant(turned, ticket, id, now, TurnBooked::Band(room.number()));
            order.leave_first(Some(ticket));
            *waiting = waiting.saturating_sub(1);
        }
        // The order is empty, or a band of another order stopped at its head: that band's
        // pass is owed, as in `fits_ahead`.
        if order.len() > 1 {
            Self::chosen(tickets, turned, (order, waiting), room, now);
        }
    }

    /// Gives turns to the tickets the order of the head's band chooses, where that band's entry
    /// says an order other than `fifo` ([`BandEntries::order_of`]). `waiting` is the order and
    /// its admission's waiting count. Only the head's band is read: if none of its tickets goes,
    /// no lower band goes. A filing runs the same pass ([`Self::fits_behind`]).
    ///
    /// No pass runs while the order's first ticket is a put-back's ([`put_back`]): nobody of its
    /// queue passes it, under any order.
    ///
    /// Out of line: an all-`fifo` spec never calls it.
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
            // No pass: the band's head goes first, and alone.
            QueueOrder::Fifo => {}
            // The smallest ticket that fits, from the band's by-size order.
            QueueOrder::SmallestFirst => {
                Self::pass_by_size(tickets, turned, waiting, room, asks);
            }
            // The band's tenants take turns in a ring.
            QueueOrder::TenantFair => {
                Self::pass::<TenantFair>(tickets, turned, waiting, room, asks);
            }
        }
    }

    /// The pass of `smallest-first` ([`SmallestFirst`]) for [`Self::chosen`]. It runs only
    /// while the band's earliest ticket is filed by size ([`Order::first_by_size`]): no ticket
    /// behind it waited longer, so its age answers for the band. A ticket ahead of an older one
    /// is not filed by size ([`Self::files_by_size`]); while it is first the band goes by
    /// arrival, so nobody passes a starved ticket that waits behind a younger one.
    ///
    /// Out of line so its band bounds stay out of the frame that every order's pass shares.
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

    /// One pass of order `C` over the band of `asks`, the head's band. `waiting` is the order
    /// and its admission's waiting count.
    ///
    /// `C` offers the band's tickets one at a time ([`Chooses::next`]), and each offered
    /// ticket's part is booked. The booking checks again: a ticket whose capacity went to
    /// another request books nothing, and the pass goes on. A ticket that books gets its turn
    /// and leaves the order. `C` hears each outcome ([`Chooses::went`]).
    ///
    /// Nobody passes a starved ticket. Under an order that gives every turn, the pass ends if
    /// the band's earliest ticket waited its entry's `starvation_threshold_ms`, and the band is
    /// `fifo` until none is starved. This test subtracts two instants (a call) where the others
    /// compare ([`Starved`]): the compare made the inlined pass slower.
    ///
    /// Inlined into its one caller.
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
            let booked = room.book(ticket.part, ticket.pools, Some(band));
            if booked {
                Self::grant(turned, ticket, at.1, now, TurnBooked::Band(room.number()));
                order.leave(&at, ticket);
                *waiting = waiting.saturating_sub(1);
            }
            by.went(order, at, booked);
        }
    }

    /// Follows a filing under a spec with a `tenant-fair` or `smallest-first` entry
    /// ([`BandEntries::own_filing`]). Ticket `id`, filed under `band` (its queue's priority),
    /// joins its tenant's line ([`Order::join_line`]) if that band's entry says `tenant-fair`,
    /// or is filed by size ([`Self::files_by_size`]) if it says `smallest-first`; then the
    /// filing's pass runs ([`Self::fits_behind`]). All under the filing's hold of the lock
    /// ([`Tickets::admit`]), so no pass runs between the filing and the line.
    ///
    /// Separate so that other filings call [`Self::fits_behind`] directly. Under entries that
    /// may evict it is called for every non-`fifo` order ([`Tickets::sought_behind`]), so the
    /// band's own entry is tested here.
    #[cold]
    #[inline(never)]
    fn lines_up(
        &mut self,
        (id, band): (u64, i32),
        asked: &Asked<'_>,
        room: &dyn Room,
        lent: u64,
        now: Instant,
    ) {
        let by = room.entries().order_of(band).0;
        if by == QueueOrder::TenantFair {
            let held = self.held.get_mut(asked.admission);
            if let Some(order) = held.and_then(|held| held.orders.get_mut(asked.model)) {
                order.join_line(&(Reverse(band), id), asked.tenant);
            }
        } else if by == QueueOrder::SmallestFirst {
            self.files_by_size((id, band), asked, now);
        }
        self.fits_behind(asked, band, room, lent, now);
    }

    /// [`Self::chosen`] over the order the ticket of `asked` just joined under `band`, under
    /// the filing's hold of the lock ([`Tickets::admit`]). An arrival never passes a waiting
    /// ticket of its queue, so it files a ticket, and its order may then choose it; its request
    /// reads the ticket, then the turn. Skipped if the new part would not fit, or unless `lent`
    /// is the spec in force (as in [`Self::wake`]).
    #[cold]
    #[inline(never)]
    fn fits_behind(
        &mut self,
        asked: &Asked<'_>,
        band: i32,
        room: &dyn Room,
        lent: u64,
        now: Instant,
    ) {
        if lent != self.under || !room.candidate(asked.part, asked.pools, band) {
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

    /// Files ticket `id`, just filed for `asked` under `band`, in its model's by-size order
    /// ([`Order::sized`]), under the filing's hold ([`Self::lines_up`]).
    ///
    /// A ticket that joins ahead of another of its band ([`Order::any_behind`]) is not filed by
    /// size. That happens to an older leader's number ([`of_an_older_term`]) and to a number
    /// minted past the count's wrap ([`File::base`]). Its wait here starts now, so the ticket
    /// behind it waited longer and the band's head would not answer for their age; it waits by
    /// arrival alone, and the band goes by arrival while it is first ([`Self::pass_by_size`]).
    ///
    /// The new ticket's issue is raised to that of the ticket just ahead of it in its band
    /// ([`Order::ahead_of`]), if that is later: two requests read their clocks before taking
    /// the lock, so a later number may carry an earlier instant. Issue order then follows
    /// number order. The deadline is not changed; the age and the counted wait read the raised
    /// issue ([`Ticket::waited`]), which is never later than this filing.
    ///
    /// Out of line: a `tenant-fair` filing never runs it.
    #[inline(never)]
    fn files_by_size(&mut self, (id, band): (u64, i32), asked: &Asked<'_>, now: Instant) {
        let held = self.held.get_mut(asked.admission);
        let Some(order) = held.and_then(|held| held.orders.get_mut(asked.model)) else {
            return;
        };
        let key = (Reverse(band), id);
        if !order.any_behind(&key) {
            order.sized(key, asked.part);
        }
        // The new ticket's issue is `now`: only a later issue just ahead of it needs a
        // lookup.
        let ahead = order.ahead_of(&key).and_then(|at| self.tickets.get(&at.1));
        if let Some(later) = ahead.map(|ticket| ticket.issued).filter(|&at| at > now) {
            if let Some(ticket) = self.tickets.get_mut(&id) {
                ticket.issued = later;
            }
        }
    }

    /// After a spec is applied ([`Tickets::applied`]): files by size the tickets of every band
    /// whose entry says `smallest-first` under it, and drops the by-size order of a band that
    /// no longer says it ([`Order::sized_again`]). A ticket ahead of an older one is not filed
    /// by size, judged by each record's issue: a ticket filed under another order carries its
    /// request's own clock, which no filing raised.
    ///
    /// For a spec that brings `smallest-first` to a band, this closes the window of the change.
    /// Before it, requests of the new spec filed by size with raised issues, and requests of the
    /// old one filed behind them on their own clocks; no by-size pass ran on that band, since
    /// orders are woken only on the rooms in force, where the band went by arrival
    /// ([`Self::turns_by_size`]). Tickets filed in that window are filed again here, like any
    /// other.
    ///
    /// Out of line: without by-size tickets or `smallest-first`, it only reads each order's
    /// room.
    #[cold]
    #[inline(never)]
    fn sized_again(&mut self, rooms: &impl Rooms) {
        // Only on the spec in force, as the orders are woken.
        if rooms.number() != self.under {
            return;
        }
        self.each_order(rooms, |tickets, _, (order, _), room| {
            let entries = room.as_ref().map(Room::entries);
            // Only an entry that ages can say `smallest-first`: a spec that says
            // `best-fit` or `tenant-fair` and not this order files nothing again.
            let says = entries.is_some_and(|entries| {
                let by_size = |entry: &BandTerms| entry.queue_order == QueueOrder::SmallestFirst;
                entries.ageing().any(by_size)
            });
            if !says && !order.keeps_by_size() {
                return;
            }
            let by_size = |band| {
                entries.is_some_and(|entries| entries.order_of(band).0 == QueueOrder::SmallestFirst)
            };
            let record = |id| tickets.get(&id).map(|ticket| (ticket.part, ticket.issued));
            order.sized_again(by_size, record);
        });
    }

    /// Moves `ticket` to `Turned`, clearing any prior remote listing before listing the turn.
    #[inline(always)]
    fn grant(
        turned: &mut FxHashMap<GatewayId, Arc<Turned>>,
        ticket: &mut Ticket,
        id: u64,
        now: Instant,
        booked: TurnBooked,
    ) {
        Self::untell(turned, ticket, id);
        ticket.turn(now, booked);
        Self::tell(turned, ticket, id);
    }

    /// Removes `ticket` from its remote gateway's turn list; returns whether an entry stood there.
    #[inline(always)]
    fn untell(turned: &FxHashMap<GatewayId, Arc<Turned>>, ticket: &Ticket, id: u64) -> bool {
        if ticket.gateway != GatewayId::LOCAL {
            if let Some(place) = ticket.place(id) {
                if let Some(list) = turned.get(&ticket.gateway) {
                    return list.left(place);
                }
            }
        }
        false
    }

    /// Restores an unlisted-pool wake that received no turn to `Waiting` with a fresh waiter,
    /// keeping its deadline, queue order, and host ownership.
    #[cold]
    #[inline(never)]
    fn rearm_asked(&mut self, id: u64, room: &dyn Room) {
        if let Some(ticket) = self.tickets.get_mut(&id) {
            Self::untell(&self.turned, ticket, id);
            ticket.stands = Stands::Waiting;
            let waiter = self.spare_waiters.take(Waiter {
                end: AtomicU32::new(0),
                wake: Notify::new(),
                deadline: ticket.waiter.deadline,
                seed: ticket.waiter.seed,
                terms: room.terms(),
                taken: AtomicBool::new(true),
            });
            let old = std::mem::replace(&mut ticket.waiter, waiter);
            self.spare_waiters.keep(old);
        }
    }

    /// Lists `ticket`, number `id`, just granted, for its gateway's session. A local ticket is
    /// listed nowhere.
    // Always inlined: with a second caller it went out of line, and every turn paid for the
    // call.
    #[inline(always)]
    fn tell(turned: &mut FxHashMap<GatewayId, Arc<Turned>>, ticket: &Ticket, id: u64) {
        if ticket.gateway != GatewayId::LOCAL {
            if let Some(place) = ticket.place(id) {
                turned.entry(ticket.gateway).or_default().list(place);
            }
        }
    }

    /// Lists `lease`, which an arrival chose to evict, for the session of `gateway`
    /// ([`Turned::name`]); returns whether it was listed. Called with the lock taken again for
    /// this alone, after the arrival's filing ([`Tickets::sought`]). A gateway whose session
    /// never took its list (one too old to take tickets) has none here, and a full list takes
    /// no more: such a lease reaches nobody, and is counted as `untold` ([`Tries`]).
    ///
    /// Out of line: only an arrival that named a lease calls it.
    #[cfg(feature = "controller")]
    #[cold]
    #[inline(never)]
    fn name_out(&self, gateway: GatewayId, lease: u64) -> bool {
        let turned = self.turned.get(&gateway);
        turned.is_some_and(|turned| turned.name(lease))
    }

    /// Removes ticket `id` from the file and, if it waits, from its order; a granted one
    /// leaves its gateway's list ([`Turned::left`]). Returns the ticket and whether it waited
    /// and left its order empty: no turn follows then ([`Self::left`]).
    fn leave(&mut self, id: u64) -> Option<(Ticket, bool)> {
        let ticket = self.tickets.remove(&id)?;
        let mut emptied = false;
        if ticket.stands.in_order() {
            if let Some(held) = self.held.get_mut(&*ticket.admission) {
                if let Some(order) = held.orders.get_mut(&*ticket.model) {
                    order.leave(&(Reverse(ticket.band), id), &ticket);
                    emptied = order.is_empty();
                }
                held.waiting = held.waiting.saturating_sub(1);
            }
        }
        Self::untell(&self.turned, &ticket, id);
        Some((ticket, emptied))
    }

    /// After a ticket left: counts its `end` after the wait that ended at `until`
    /// ([`Ticket::ended`]), releases its turn's booking if that is on this room
    /// ([`Stands::Turned`]), and wakes its order on the spec in force. A booking on an older
    /// spec's room is not released: those load limits are gone.
    ///
    /// `rooms` may be a later spec than [`Tickets::applied`] has seen. If it no longer queues
    /// the ticket, the end is counted under the admission's name ([`Rooms::unheld`]), a starved
    /// turn as aged ([`Ticket::counted_as`]).
    ///
    /// With `emptied` no turn follows: the room is told that no ticket waits, on the spec in
    /// force only.
    fn left<'a, R: Rooms>(
        &mut self,
        ticket: &Ticket,
        emptied: bool,
        (end, until): (TicketEnd, Instant),
        rooms: &'a R,
        now: Instant,
    ) -> Option<DeferredSeek<R::Room<'a>>> {
        let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
        // A turn survives a push even if its admission does not.
        if let Stands::Turned(_, booked) = ticket.stands {
            if let Some(on) = booked.room() {
                if room.as_ref().is_none_or(|room| room.number() != on) {
                    self.first.finish(on, matches!(end, TicketEnd::Turn));
                }
            }
        }
        let room = match room {
            Some(room) => room,
            None => {
                if ticket.counts != Counts::Nothing {
                    let (end, waited) = (ticket.counted_as(end), ticket.waited(until));
                    rooms.unheld(&ticket.admission, ticket.stated, end, waited);
                }
                return None;
            }
        };
        ticket.ended(&room, end, until);
        let unbook = matches!(ticket.stands, Stands::Turned(_, booked) if booked.room() == Some(room.number()));
        let clear_waits = emptied && rooms.number() == self.under;
        let mut cleanup = LeftCleanup {
            room: &room,
            part: ticket.part,
            pools: ticket.pools,
            unbook,
            unbook_hold: false,
            clear_waits,
        };
        rooms.refresh_unobservable(&room);
        if cleanup.unbook {
            cleanup.unbook_hold = room.begin_unbook_hold();
            cleanup.unbook = false;
            room.unbook(ticket.part, ticket.pools);
            rooms.refresh_unobservable(&room);
            if cleanup.unbook_hold {
                cleanup.unbook_hold = false;
                room.end_unbook_hold();
            }
        }
        if emptied {
            if cleanup.clear_waits {
                cleanup.clear_waits = false;
                room.waits(false);
            }
            return None;
        }
        drop(cleanup);
        let ages = room.entries().ages();
        self.wake(
            &ticket.admission,
            &ticket.model,
            &room,
            ages,
            rooms.number(),
            now,
        );
        self.deferred_for(&ticket.admission, &ticket.model, &room, rooms.number(), now)
            .map(|id| DeferredSeek(id, rooms.number(), room))
    }

    /// Every order, and its rings, keeps only the tickets that wait ([`Order::keep_waiting`]).
    fn keep_waiting(&mut self) {
        let tickets = &self.tickets;
        for held in self.held.values_mut() {
            for order in held.orders.values_mut() {
                order.keep_waiting(tickets);
            }
        }
    }

    /// The numbers of every ticket `gateway` holds, in any state.
    #[cfg(any(test, feature = "controller"))]
    fn held_by(&self, gateway: GatewayId) -> Vec<u64> {
        let theirs = |(&id, ticket): (&u64, &Ticket)| (ticket.gateway == gateway).then_some(id);
        self.tickets.iter().filter_map(theirs).collect()
    }

    /// Removes each ticket of `gone` as given up ([`TicketEnd::Client`]): a booked turn is
    /// released, and each order a ticket left is woken.
    #[cfg(any(test, feature = "controller"))]
    fn leave_as_given_up<'a, R: Rooms>(
        &mut self,
        gone: Vec<u64>,
        rooms: &'a R,
        now: Instant,
    ) -> Vec<DeferredSeek<R::Room<'a>>> {
        let mut deferred = Vec::new();
        for id in gone {
            if let Some((ticket, emptied)) = self.leave(id) {
                if let Some(seek) =
                    self.left(&ticket, emptied, (TicketEnd::Client, now), rooms, now)
                {
                    if !deferred
                        .iter()
                        .any(|DeferredSeek(d_id, _, _)| *d_id == seek.0)
                    {
                        deferred.push(seek);
                    }
                }
                self.spare_waiters.keep(ticket.waiter);
            }
        }
        // Drop candidates already turned or removed later in the same locked pass.
        deferred.retain(|DeferredSeek(id, _, _)| self.still_waiting(*id));
        deferred
    }

    /// Removes every ticket as given up and counts no end. The waiting ones are marked closed
    /// first, so the orders empty in one pass ([`Self::keep_waiting`]) by each ticket's record,
    /// and no order is woken for a turn no ticket is left to take.
    #[cfg(any(test, feature = "controller"))]
    fn leave_all<R: Rooms>(&mut self, rooms: &R, now: Instant) {
        for (&id, ticket) in &mut self.tickets {
            if ticket.stands.in_order() {
                Self::untell(&self.turned, ticket, id);
                ticket.stands = Stands::Closed;
            }
        }
        for held in self.held.values_mut() {
            held.waiting = 0;
        }
        self.keep_waiting();
        for (id, mut ticket) in std::mem::take(&mut self.tickets) {
            if let (Some(place), Some(turned)) =
                (ticket.place(id), self.turned.get(&ticket.gateway))
            {
                turned.left(place);
            }
            ticket.counts = Counts::Nothing;
            self.left(&ticket, true, (TicketEnd::Client, now), rooms, now);
            self.spare_waiters.keep(ticket.waiter);
        }
    }

    /// A model's tickets share a plan. Its head supplies the pools for the
    /// whole order. Visiting in place avoids copying names on every release.
    fn each_order<'a, R: Rooms>(
        &mut self,
        rooms: &'a R,
        mut each: impl FnMut(
            &mut FxHashMap<u64, Ticket>,
            &mut FxHashMap<GatewayId, Arc<Turned>>,
            (&mut Order, &mut u32),
            Option<R::Room<'a>>,
        ),
    ) {
        for (admission, held) in &mut self.held {
            for (model, order) in &mut held.orders {
                let Some(first) = order.first().and_then(|(_, id)| self.tickets.get(id)) else {
                    continue;
                };
                let room = rooms.room(admission, model, first.pools);
                each(
                    &mut self.tickets,
                    &mut self.turned,
                    (order, &mut held.waiting),
                    room,
                );
            }
        }
    }

    fn wake_all<'a, R: Rooms>(
        &mut self,
        rooms: &'a R,
        now: Instant,
    ) -> Vec<DeferredSeek<R::Room<'a>>> {
        let mut deferred = Vec::new();
        if rooms.number() != self.under {
            return deferred;
        }
        let under = self.under;
        self.each_order(rooms, |tickets, told, (order, waiting), room| {
            if let Some(room) = room {
                rooms.refresh_unobservable(&room);
                let ages = room.entries().ages();
                Self::wake_order(tickets, told, (order, waiting), &room, ages, now);
                if let Some(id) = Self::deferred_from_order(tickets, order, &room, under, now) {
                    deferred.push(DeferredSeek(id, under, room));
                }
            }
        });
        deferred
    }

    /// Offer each unused eviction to its order at upkeep. A ticket must still
    /// fit. If none can take the turn, try again at the next pass.
    #[cold]
    #[inline(never)]
    fn hand_owed(&mut self, rooms: &impl Rooms, now: Instant) {
        if rooms.number() != self.under {
            return;
        }
        self.each_order(rooms, |tickets, told, (order, waiting), room| {
            if let Some(room) = room {
                rooms.refresh_unobservable(&room);
                Self::hand_owed_of(&room, |handed, ages| {
                    Self::wake_order(tickets, told, (order, waiting), handed, ages, now);
                });
            }
        });
    }

    /// Offer owed turns at upkeep and when a put-back joins its order.
    fn hand_owed_of(room: &impl Room, mut wake: impl FnMut(&Handed<'_>, bool)) {
        while let Some(owing) = room.owing() {
            let handed = Handed {
                room: owing,
                left: Cell::new(true),
            };
            wake(&handed, owing.hold().entries.ages());
            if handed.left.get() {
                if let Some(list) = owing.put_out_list() {
                    list.owe();
                }
                break;
            }
        }
    }
}

/// What a controller's engine counts of the leases it named for eviction ([`Turned::name`]),
/// for its log only.
///
/// - `sent`: the frames sessions wrote, one lease each.
/// - `put_out`: named leases that ended as given up before their first byte.
/// - `lost`: named leases that ended any other way, mostly because a byte went first. A
///   request refused just as its worker's answer ends was evicted, yet counts here.
/// - `untold`: names no frame carried: the session took no list, or it was full
///   ([`NAMED_MOST`]). Such a lease also counts as lost at its end.
///
/// A named lease that has not ended is in neither `put_out` nor `lost`.
#[cfg(feature = "controller")]
#[derive(Debug, Default)]
pub(super) struct Tries {
    sent: AtomicU64,
    put_out: AtomicU64,
    lost: AtomicU64,
    untold: AtomicU64,
    /// The four counts as last logged, and when.
    said: Mutex<([u64; 4], Option<Instant>)>,
}

/// The least time between two log lines of the counts ([`Tries::say`]).
#[cfg(feature = "controller")]
const TRIES_SAID_EVERY: Duration = Duration::from_secs(60);

#[cfg(feature = "controller")]
impl Tries {
    /// `frames` frames left, each naming one lease.
    fn sent(&self, frames: u64) {
        self.sent.fetch_add(frames, Ordering::Relaxed);
    }

    /// A named lease ended as given up before its first byte: its request was evicted.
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

    /// The four counts: `sent`, `put_out`, `lost`, `untold`.
    fn read(&self) -> [u64; 4] {
        let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
        [&self.sent, &self.put_out, &self.lost, &self.untold].map(read)
    }

    /// Logs the counts in one line if one moved since the last line. With `now` (an upkeep
    /// pass), at most once per [`TRIES_SAID_EVERY`]; with `None` (the close), at once. Takes
    /// no lock while every count is zero.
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
    /// The counts of leases named for eviction.
    #[cfg(feature = "controller")]
    pub(super) tries: Tries,
}

/// The hold of the file's lock from a later spec's store to its push ([`Tickets::pushing`]).
#[derive(Debug)]
pub(crate) struct Pushing<'a>(MutexGuard<'a, File>);

impl Pushing<'_> {
    /// Tells each room of the later spec that holds a waiting ticket's request that a ticket
    /// waits ([`Room::waits`]), ahead of its store: a request that fits such a room then waits
    /// for the push and passes no waiting ticket.
    pub(crate) fn tells(&self, rooms: &impl Rooms) {
        for ticket in self.0.tickets.values() {
            if !ticket.stands.in_order() {
                continue;
            }
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            if let Some(room) = room.filter(|room| room.holds(ticket.stated)) {
                room.waits(true);
            }
        }
    }

    /// The later spec is stored: the push ([`Tickets::applied`]), under the hold taken ahead
    /// of the store. The lock is released after it.
    pub(crate) fn applied(mut self, rooms: &impl Rooms, now: Instant) {
        Tickets::applied(&mut self.0, rooms, now);
    }
}

impl Tickets {
    pub(super) fn first_pass(&self) -> FirstPass {
        self.file.lock().first.clone()
    }

    /// An empty file under the spec that lends `rooms` ([`File::under`]). It draws where its
    /// count under a controller's term starts ([`File::base`]), as [`membership::base`] does.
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

    /// A held-band request the open gate did not pass: it is decided, takes a ticket, or is
    /// refused. `room` is the request's own; `rooms` lends the rooms of other tickets.
    ///
    /// Behaviour:
    ///
    /// - A request lent a spec older than the spec in force passes with nothing booked,
    ///   takes no ticket, and owns no ticket on file.
    /// - A stated ticket is the request's own if its gateway holds it, the close did not end
    ///   it, and it is of the request's model and pools. If its turn came, the request passes
    ///   whichever admission the spec now names: with the turn's booking if that is on the
    ///   request's own room, else with nothing booked (the booking is released on the ticket's
    ///   room). If it still waits under the request's admission, the same ticket is answered
    ///   again with the wait it has left: a gateway asks again after a retry or a new session.
    /// - Any other stated ticket of the gateway leaves the file as given up, and the request
    ///   is a new arrival. Another gateway's ticket, or one the close ended, is ignored and
    ///   stays.
    /// - At a pool with no worker a new arrival passes with nothing booked. Otherwise it
    ///   passes if nothing of its queue or a higher one waits and it fits; if not, it takes a
    ///   ticket, unless the file is closed, the admission's or its band entry's cap is reached
    ///   ([`Held::of_entry`]), or its host holds no requests ([`Asked::holds`], refused as at
    ///   the cap). The ticket waits the admission's or band entry's timeout, or the request's
    ///   `wait_left` if shorter.
    /// - Under entries that age, a starved ticket that fits goes before a new arrival of any
    ///   band ([`File::starved_ahead`]).
    /// - Under a controller, an arrival may state a number an older leader minted
    ///   ([`of_an_older_term`]) that this file does not hold. It keeps that number, so it sorts
    ///   ahead of every ticket this leader mints in its band. No other stated number is kept: a
    ///   ticket that leaves the file at this ask gives up its number. Nor is one another
    ///   gateway's dropped ticket holds ([`ChargedHere`]).
    /// - A request whose ticket a take of the lead dropped ([`Self::lead_taken`]) keeps that
    ///   ticket's number and charge. While its end is owed ([`Paid::owed`]), the request is not
    ///   counted held again: filed again, its ticket counts that end, its wait running from this
    ///   filing. Decided at once, the dropped ticket ends as a turn where the request passes, as
    ///   given up where the hold is full and as closed where it is closed.
    /// - A decision of a term below the last take passes with nothing booked, as one under an
    ///   older spec does.
    /// - After a filing, under the same hold of the lock, a non-`fifo` order may give the new
    ///   ticket its turn at once ([`File::fits_behind`]), after a `tenant-fair` line or a filing
    ///   by size ([`File::lines_up`]). The answer is still the ticket; its request then reads
    ///   the turn. Under entries that may evict, an arrival that states no ticket then looks for
    ///   a request to evict, with the lock released ([`Self::sought_behind`]).
    /// - The file's own filing of a put-back ([`PUT_BACK`], [`Self::put_back`]) is filed over a
    ///   pool with no worker and over both caps, for the wait left to it ([`Asked::wait_left`]),
    ///   by no entry's words, with nothing booked: its part is booked at its turn.
    ///
    /// Out of line: a request that fits without the lock never calls it.
    #[inline(never)]
    pub(crate) fn admit(
        &self,
        asked: &Asked<'_>,
        room: &dyn Room,
        rooms: &impl Rooms,
        now: Instant,
    ) -> Admitted {
        self.admit_with_aged(asked, room, rooms, now).0
    }

    /// [`Self::admit`], also reporting whether a passed ticket took up an aged booking.
    #[inline(never)]
    pub(crate) fn admit_with_aged(
        &self,
        asked: &Asked<'_>,
        room: &dyn Room,
        rooms: &impl Rooms,
        now: Instant,
    ) -> (Admitted, bool) {
        // A case's step runs here, ahead of the file's lock.
        #[cfg(test)]
        tests::run_at_the_file();
        let mut locked = self.file.lock();
        let file = &mut *locked;
        if rooms.number() < file.under || of_an_older_term(asked.minted_under, file.led) {
            return (Admitted::Passed { booked: None }, false);
        }
        // What the request paid under an earlier lead: this ask answers it, whatever the answer.
        let mut paid = asked
            .ticket
            .and_then(|id| file.charged_here.take(id, asked, rooms, now));
        // The stated ticket, if its gateway holds it and the close did not end it: is it
        // of the request's model and pools, and of its admission?
        let stated = asked.ticket.and_then(|id| {
            let ticket = file.tickets.get(&id)?;
            let theirs = ticket.gateway == asked.gateway && ticket.stands != Stands::Closed;
            let plan = *ticket.model == *asked.model && ticket.pools == asked.pools;
            let named = *ticket.admission == *asked.admission;
            theirs.then_some((id, plan, named, ticket.waiter.deadline, ticket.stands))
        });
        // The number a new arrival keeps: one an older leader minted, which this file does
        // not hold, or that of its ticket a take of the lead dropped.
        let older = |id: &u64| of_an_older_term(*id, asked.minted_under);
        let free = |id: &u64| !file.tickets.contains_key(id) && !file.charged_here.holds(*id);
        let kept = asked
            .ticket
            .filter(|id| paid.is_some() || (older(id) && free(id)));
        // A request an earlier lead held keeps the charge it paid there, and was counted held
        // there unless a later spec counted its end.
        let returned = paid.as_ref().is_some_and(Paid::owed);
        let listable = asked.ticket.is_none() || paid.as_ref().is_some_and(|paid| !paid.starved());
        let mut deferred_left = None;
        match stated {
            Some((id, true, true, deadline, Stands::Asked(_))) => {
                let lent = rooms.number();
                file.rearm_asked(id, room);
                let seeker = file.claim_deferred_seek(id, lent, room, now);
                drop(locked);
                if let Some(seeker) = seeker {
                    self.seek_with(id, lent, room, seeker, now);
                }
                return (Self::held_still(id, deadline, now), false);
            }
            Some((id, true, true, deadline, Stands::Waiting)) => {
                return (Self::held_still(id, deadline, now), false);
            }
            // Its own at its turn, or a ticket that is not its own.
            Some((id, plan, ..)) => {
                if let Some((ticket, emptied)) = file.leave(id) {
                    // A granted ticket is the request's if model and pools match. The
                    // request had its turn: no admission holds it again, whichever one the
                    // spec now names.
                    let own = plan && matches!(ticket.stands, Stands::Turned(..));
                    // The turn's booking goes to the request only if it is on the
                    // request's own room. One on an older spec's room stood on load limits
                    // that are gone, and one on another admission's room is released there.
                    let on = room.number();
                    let booked = match ticket.stands {
                        Stands::Turned(_, booked) if booked.room() == Some(on) => {
                            Some(booked.is_aged())
                        }
                        _ => None,
                    };
                    if let Some(aged) = booked.filter(|_| own) {
                        ticket.taken_up(room, now, asked.seed);
                        let booked = Some((ticket.part, ticket.pools));
                        file.spare_waiters.keep(ticket.waiter);
                        return (Admitted::Passed { booked }, aged);
                    }
                    // The ask took the turn up if the ticket is the request's own: a turn,
                    // counted on the ticket's room. Any other ticket handed back is given up.
                    let end = if own {
                        TicketEnd::Turn
                    } else {
                        TicketEnd::Client
                    };
                    let deferred = file.left(&ticket, emptied, (end, now), rooms, now);
                    file.spare_waiters.keep(ticket.waiter);
                    if own {
                        drop(locked);
                        self.seek_deferred(deferred, now);
                        return (Admitted::Passed { booked: None }, false);
                    }
                    deferred_left = deferred;
                }
            }
            None => {}
        }
        let answer = 'admit: {
            // A put-back is filed over a pool with no worker (its turn passes it as an arrival
            // passes here), over both caps for the wait left to it, and by no entry's words.
            let back = asked.minted_under == PUT_BACK;
            if room.unstaffed() && !back {
                break 'admit Admitted::Arrived {
                    booked: None,
                    returned,
                    listable,
                };
            }
            let mut terms = room.terms();
            if back {
                terms.queue_size = u16::MAX;
                terms.queue_timeout = asked.wait_left.unwrap_or(terms.queue_timeout);
            }
            // The admission's record and the model's order with their keys, so a new ticket
            // reuses the keys without a second lookup.
            let mut on_file = file.held.get_key_value(asked.admission);
            let mut order_on_file =
                on_file.and_then(|(_, held)| held.orders.get_key_value(asked.model));
            let mut full =
                on_file.is_some_and(|(_, held)| held.waiting >= u32::from(terms.queue_size));
            let mut first = order_on_file.and_then(|(_, order)| order.first()).copied();
            // The two keys, cloned only on the starved path: that pass borrows the whole file.
            let mut names = None;
            // Set where the band entry's cap refused alone, with room left in the admission's.
            let mut band_alone = false;
            let entries = room.entries();
            // The band the ticket is filed under: its queue's own priority, the last band of the
            // entry that names the number ([`BandEntries::only`] for one plain queue).
            let mut band = entries.only();
            if !entries.plain() {
                let own = entries.of_band(asked.band);
                band = own.map_or_else(|| entries.queue_of(asked.band), |own| own.bands.1);
                // Starved tickets go before a new arrival when a ticket waits: out of line,
                // and never under entries that do not age. The pass returns what the arrival
                // reads after it.
                let of_entry = if back {
                    OfEntry::Unnamed
                } else if entries.ages() && first.is_some() {
                    // A waiting ticket means both records exist. Their keys are cloned here
                    // rather than read again after the pass: a second read of either map in
                    // this body outlined both lookups on every filing.
                    names = on_file
                        .zip(order_on_file)
                        .map(|((admission, _), (model, _))| {
                            (Arc::clone(admission), Arc::clone(model))
                        });
                    (on_file, order_on_file) = (None, None);
                    let lent = (rooms.number(), terms.queue_size);
                    let (of_entry, filled, heads) = file.starved_ahead(asked, room, lent, now, own);
                    (full, first) = (filled, heads);
                    of_entry
                } else {
                    Held::of_entry(on_file.map(|(_, held)| held), own)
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
            // A kept number sorts where its order has it: after higher bands, and after older
            // numbers of its own band. A put-back books nothing here: its part is booked at its turn.
            let ahead = back
                || first.is_some_and(|(Reverse(stands), id)| match kept {
                    Some(kept) => (Reverse(stands), id) < (Reverse(band), kept),
                    None => stands >= band,
                });
            // Set the flag first: a load report that frees capacity after the test below
            // reads it and wakes the order.
            room.waits(true);
            // An arrival that no ticket stands ahead of passes where a worker
            // of each pool has room beyond the turns out. It takes no turn,
            // and writes no count.
            if !ahead && room.arrives(asked.part, asked.pools, asked.band) {
                room.waits(first.is_some());
                break 'admit Admitted::Arrived {
                    booked: Some((asked.part, asked.pools)),
                    returned,
                    listable,
                };
            }
            if file.closed || full || !asked.holds {
                room.waits(first.is_some());
                let retry_after_secs = terms.hint(asked.seed);
                break 'admit if file.closed {
                    Admitted::Closed {
                        retry_after_secs,
                        returned,
                    }
                } else {
                    // A request of a host that holds none is refused as at the admission's
                    // cap, whatever its band's entry says.
                    Admitted::Full {
                        retry_after_secs,
                        band_alone: band_alone && asked.holds,
                        returned,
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
            // A dropped ticket's request files with the charge it paid, the term that charged it,
            // the end still owed and its starved turn. Its issue is this filing's, as every
            // ticket's is: the orders read issue order as number order.
            let (under, filed_under, charged_cached, held_blocks, starved) =
                paid.take().map_or_else(
                    || {
                        let under = rooms.number();
                        let (gateway, stated) = (asked.gateway, asked.ticket);
                        let word = found::filed_under(gateway, stated, under, asked.minted_under);
                        (under, word, 0, asked.held_blocks, false)
                    },
                    |paid| {
                        (
                            paid.under,
                            paid.filed_under,
                            paid.cached,
                            paid.held_blocks,
                            paid.starved(),
                        )
                    },
                );
            let held = file.held.entry(Arc::clone(&admission)).or_default();
            held.waiting += 1;
            held.orders
                .entry(Arc::clone(&model))
                .or_default()
                .join((Reverse(band), id), asked);
            let wait = asked
                .wait_left
                .map_or(terms.queue_timeout, |left| left.min(terms.queue_timeout));
            let waiter = file.spare_waiters.take(Waiter {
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
                    band,
                    stated: asked.band,
                    part: asked.part,
                    pools: asked.pools,
                    gateway: asked.gateway,
                    stands: Stands::Waiting,
                    issued: now,
                    under,
                    filed_under,
                    counts: Counts::End,
                    starved,
                    seek: Seek::Idle,
                    held_blocks,
                    charged_cached,
                    waiter,
                },
            );
            // The filing's rows beside the file's own, out of line: a spec whose entries all
            // say `fifo` and may not evict reads one byte here and nothing more.
            //
            // The file is held from a later spec's store to its push (`Self::pushing`), so no
            // request of that spec files here ahead of the push. A put-back runs none of them: it
            // joins no line, is filed by no size, runs no pass and puts nobody out.
            if entries.files_apart() && !back {
                if entries.puts_out() {
                    let filed = (id, band, wait, !returned);
                    return (
                        self.sought_behind(
                            locked,
                            asked,
                            room,
                            rooms.number(),
                            now,
                            filed,
                            deferred_left,
                        ),
                        false,
                    );
                }
                // The filing's pass, under this hold; a `tenant-fair` line or a filing by size
                // comes first, in a call of its own.
                if entries.own_filing() {
                    file.lines_up((id, band), asked, room, rooms.number(), now);
                } else {
                    file.fits_behind(asked, band, room, rooms.number(), now);
                }
            }
            Admitted::Held {
                id,
                max_wait_micros: u32::try_from(wait.as_micros()).unwrap_or(u32::MAX),
                filed: !returned,
            }
        };
        // Decided at once, a returned request ends its dropped ticket: as a turn where it passes,
        // and where it is refused as the close or a ticket handed back ends one on file.
        if let Some(mut paid) = paid {
            let end = match answer {
                Admitted::Passed { .. } | Admitted::Arrived { .. } | Admitted::Held { .. } => {
                    TicketEnd::Turn
                }
                Admitted::Full { .. } => TicketEnd::Client,
                Admitted::Closed { .. } => TicketEnd::Closed,
            };
            paid.ended(rooms, end, now);
        }
        let deferred_left =
            deferred_left.filter(|DeferredSeek(id, _, _)| locked.still_waiting(*id));
        drop(locked);
        self.seek_deferred(deferred_left, now);
        (answer, false)
    }

    /// The rest of a filing under entries that may evict (`can_preempt`), after
    /// [`Self::admit`] filed ticket `id` under `band` and handed over its hold of the lock as
    /// `locked`. First the filing's pass, under that hold, if an entry says a non-`fifo` order.
    /// Then, with the lock released, the arrival looks for one request to evict
    /// ([`Self::sought`]), unless it stated a ticket: an ask that keeps an older leader's number
    /// looks for nobody, though its request may be listed ([`Self::listed`]). Answers the
    /// ticket, with `wait` as its longest wait and `filed` as it counts.
    ///
    /// Out of line so that [`Self::admit`] stays small for a spec without the right.
    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "continuation of Tickets::admit holding the file guard and optional deferred seek"
    )]
    fn sought_behind<R: Room>(
        &self,
        mut locked: MutexGuard<'_, File>,
        asked: &Asked<'_>,
        room: &dyn Room,
        lent: u64,
        now: Instant,
        (id, band, wait, filed): (u64, i32, Duration, bool),
        deferred_left: Option<DeferredSeek<R>>,
    ) -> Admitted {
        if room.entries().chooses() {
            // The ticket's line or its filing by size first, as its band's order says.
            locked.lines_up((id, band), asked, room, lent, now);
        }
        let deferred_left =
            deferred_left.filter(|DeferredSeek(id, _, _)| locked.still_waiting(*id));
        drop(locked);
        self.seek_deferred(deferred_left, now);
        if asked.ticket.is_none() {
            self.sought(id, room, band, now);
        } else {
            self.listed(id, room, band, now);
        }
        Admitted::Held {
            id,
            max_wait_micros: u32::try_from(wait.as_micros()).unwrap_or(u32::MAX),
            filed,
        }
    }

    /// After ticket `id` was filed under entries that may evict: what the arrival of `band`
    /// does besides waiting, on its room `room`.
    ///
    /// [`Room::sought`] is read first, without the lock. If the request can never be listed
    /// and nobody is listed to evict, it returns without taking the lock again. A ticket whose
    /// request may be listed moves to [`Counts::Listed`]. If an evictable request is listed and
    /// the ticket heads its order with no starved ticket ahead ([`File::seeks`]), the arrival
    /// tries once to evict one request ([`Room::put_out_checked`]). If an unobservable
    /// `sent.in_flight` unbook hold or stale refresh is active, the attempt is deferred until
    /// that refresh completes and the waiting order has been woken. The freed capacity is not
    /// kept for the arrival: its ticket waits as any does, and the evicted request's end hands
    /// the capacity to the order ([`Self::handed`]).
    ///
    /// Lock order: the eviction runs with the file's lock released. The list of placed requests
    /// has its own lock, and no caller holds both.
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
        if let Some((lent, seeker)) = seeker {
            self.seek_with(id, lent, room, seeker, now);
        }
    }

    /// [`Self::sought`] without the search: ticket `id`, kept from an older number, moves to
    /// [`Counts::Listed`] if its request may be listed, so its turn tells its room.
    #[cold]
    #[inline(never)]
    fn listed(&self, id: u64, room: &dyn Room, band: i32, now: Instant) {
        let (listed, _) = room.sought(band);
        if listed {
            self.file
                .lock()
                .seeks(id, (true, false), room.entries(), now);
        }
    }

    /// Executes one claimed eviction attempt for ticket `id` on `room` outside
    /// `self.file`. When [`Room::put_out_checked`] returns [`PutOut::Deferred`],
    /// marks `id` as [`Seek::Deferred`] under `self.file` and either leaves it
    /// for the completing refresh (when `room.unbooking_closed()` is still true)
    /// or revalidates, claims, and retries immediately once the hold has cleared.
    #[cold]
    #[inline(never)]
    fn seek_with(
        &self,
        id: u64,
        lent: u64,
        room: &dyn Room,
        mut seeker: (Part, u8, i32),
        now: Instant,
    ) {
        loop {
            let (part, pools, band) = seeker;
            match room.put_out_checked(part, pools, band) {
                PutOut::Evicted(_) => {
                    // The evicted request may be a controller's, listed by its lease: the
                    // eviction left that lease with this thread, and it is taken here. The
                    // gateway's session is notified, with the file's lock taken again for that
                    // list alone. A name no list took is counted as untold. A local request
                    // leaves no lease, and its eviction takes the lock no second time.
                    #[cfg(feature = "controller")]
                    if let Some((gateway, lease)) = put_out::take_named() {
                        if !self.file.lock().name_out(gateway, lease) {
                            self.tries.untold();
                        }
                    }
                    return;
                }
                PutOut::None => return,
                PutOut::Deferred => {
                    #[cfg(test)]
                    tests::run_at_the_seek_deferred();
                    let mut file = self.file.lock();
                    if !file.defer_seek(id) {
                        return;
                    }
                    if room.unbooking_closed() {
                        return;
                    }
                    let Some(next) = file.claim_deferred_seek(id, lent, room, now) else {
                        return;
                    };
                    seeker = next;
                }
            }
        }
    }

    pub(super) fn seek_deferred<R: Room>(&self, deferred: Option<DeferredSeek<R>>, now: Instant) {
        if let Some(DeferredSeek(id, lent, room)) = deferred {
            let seeker = self.file.lock().claim_deferred_seek(id, lent, &room, now);
            if let Some(seeker) = seeker {
                self.seek_with(id, lent, &room, seeker, now);
            }
        }
    }

    fn seek_all<R: Room>(&self, deferred: Vec<DeferredSeek<R>>, now: Instant) {
        for DeferredSeek(id, lent, room) in deferred {
            let seeker = self.file.lock().claim_deferred_seek(id, lent, &room, now);
            if let Some(seeker) = seeker {
                self.seek_with(id, lent, &room, seeker, now);
            }
        }
    }

    /// Offer one turn after restating the evicted request's workers. The
    /// current room must match the listing and the ordinary turn rules apply.
    /// Returns whether a ticket took the turn together with any deferred
    /// preemption candidate to run via [`Self::seek_deferred`] after the caller
    /// releases its own locks.
    #[cold]
    #[inline(never)]
    pub(super) fn handed<'a, R: Rooms>(
        &self,
        room: &LoadLimits,
        (model, pools): (&str, u8),
        rooms: &'a R,
        now: Instant,
    ) -> (bool, Option<DeferredSeek<R::Room<'a>>>) {
        let mut file = self.file.lock();
        let lent = rooms.room(room.name(), model, pools);
        let Some(lent) = lent.filter(|lent| lent.number() == room.number()) else {
            return (true, None);
        };
        rooms.refresh_unobservable(&lent);
        let handed = Handed {
            room,
            left: Cell::new(true),
        };
        let ages = room.hold().entries.ages();
        file.wake(room.name(), model, &handed, ages, rooms.number(), now);
        let deferred = file
            .deferred_for(room.name(), model, &lent, rooms.number(), now)
            .map(|id| DeferredSeek(id, rooms.number(), lent));
        (!handed.left.get(), deferred)
    }

    /// A request that an arrival put out ahead of its first byte waits
    /// again: its ticket is filed first among the waiting tickets of its
    /// queue. `back` is the request as its listing
    /// kept it, and `rooms` the document in force, which may be a later
    /// one than placed the request.
    ///
    /// **Its place.** The ticket stands ahead of every waiting ticket of
    /// its queue: its number is minted under the file's own word for it
    /// ([`PUT_BACK`]), under every arrival's number. While it waits, no
    /// ticket of its band passes it, under any order: no pass runs while
    /// it leads its order ([`File::chosen`]). Its number says both from
    /// the instant the ask files it ([`put_back`]), so no pass on another
    /// thread meets it as any other ticket. It joins no tenant's line and
    /// is not filed by size.
    ///
    /// **Its wait.** The longest wait of its queue under the document in
    /// force, less what the request waited on a ticket before it was
    /// placed: a pushed document that changed that wait is read, as an
    /// arrival of the queue reads it. Its age runs from this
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
    /// ([`Self::local_charged`]). That is the document that issued the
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
    /// The ask writes the document in force as the one that charged, and
    /// runs no pass. The file's lock is taken once more behind it, for the
    /// rest ([`Self::filed_back`]). No ask takes the ticket up in between:
    /// its number is known to nobody until this call ends. A pass on
    /// another thread may meet it there, and that hold reads what the pass
    /// left.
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
        self.filed_back(id, back, rooms, now);
        Back::Filed {
            id,
            max_wait_micros,
        }
    }

    /// Behind the filing of ticket `id` by a put-back ([`Self::put_back`]),
    /// under one more hold of the file's lock.
    ///
    /// **Who charged it.** The ticket states the document whose limits
    /// charged the request. One that passed with no ticket was charged by
    /// the document that lent the load limits that listed it: the one in
    /// force where it lends those very load limits, and else an earlier
    /// one, which no number in force names.
    ///
    /// **A push between the two holds.** A document put in force since the
    /// filing decided the ticket where it was applied ([`Self::applied`]).
    /// This hold reads the earlier one: it writes who charged the ticket,
    /// and nothing else. The later document may hold the band again and
    /// keep the ticket waiting, and a turn given here with nothing booked
    /// passed the request by that document's load limit at its take-up.
    ///
    /// **A band held no more.** The ticket's turn comes here with nothing
    /// booked, and its end is counted here as a turn, under its
    /// admission's name: what a pushed document does with such a ticket
    /// ([`Self::applied`]). A pass on another thread may have met the
    /// ticket between the two holds, and booked its turn on the room in
    /// force. That booking ends here, and the order is woken on the room
    /// behind it. Left to stand, it kept a part of the room until the
    /// upkeep ended the turn: the request's second call asks no admission,
    /// so no ask ends it.
    ///
    /// **The order's wake.** Under a document that holds the band the
    /// order is woken once, by its own rule ([`File::wake`]). Room may
    /// have opened ahead of this call, where the request's placement ended
    /// before its host asked the wait. No report follows then, and the
    /// ticket would wait for the upkeep's next pass, past a wait that is
    /// shorter. A room that the request's own end left owed is offered
    /// first, as that pass offers it ([`File::hand_owed`]). The arrival
    /// that put the request out stands in a higher queue: where it still
    /// waits, a room goes to it first.
    #[cold]
    #[inline(never)]
    pub(crate) fn filed_back(&self, id: u64, back: &PutBack<'_>, rooms: &impl Rooms, now: Instant) {
        let admission = back.room.name();
        let in_force = rooms.number();
        let same = back
            .lent
            .is_some_and(|lent| lent.number() == back.room.number());
        let charged_under = match back.carried.under {
            Some(issued) => issued,
            None if same => in_force,
            None => in_force.wrapping_sub(1),
        };
        let (deferred_room, deferred_lent) = {
            let mut file = self.file.lock();
            let file = &mut *file;
            let Some(ticket) = file.tickets.get_mut(&id) else {
                return;
            };
            ticket.under = charged_under;
            if in_force < file.under {
                return;
            }
            match back.lent {
                None => {
                    let booked = match ticket.stands {
                        Stands::Turned(at, booked) => booked.room().and_then(|on| {
                            let room = rooms.room(admission, back.model, back.pools);
                            let room = room.filter(|room| room.number() == on);
                            if let Some(room) = &room {
                                ticket.stands = Stands::Turned(at, TurnBooked::None);
                                let mut cleanup = LeftCleanup {
                                    room,
                                    part: ticket.part,
                                    pools: ticket.pools,
                                    unbook: true,
                                    unbook_hold: false,
                                    clear_waits: false,
                                };
                                rooms.refresh_unobservable(room);
                                cleanup.unbook_hold = room.begin_unbook_hold();
                                cleanup.unbook = false;
                                room.unbook(ticket.part, ticket.pools);
                                rooms.refresh_unobservable(room);
                                if cleanup.unbook_hold {
                                    cleanup.unbook_hold = false;
                                    room.end_unbook_hold();
                                }
                            }
                            room
                        }),
                        _ => None,
                    };
                    if ticket.counts != Counts::Nothing {
                        let (end, waited) =
                            (ticket.counted_as(TicketEnd::Turn), ticket.waited(now));
                        rooms.unheld(admission, ticket.stated, end, waited);
                        ticket.counts = Counts::Nothing;
                    }
                    if ticket.stands.in_order() {
                        File::grant(&mut file.turned, ticket, id, now, TurnBooked::None);
                        if let Some(held) = file.held.get_mut(admission) {
                            if let Some(order) = held.orders.get_mut(back.model) {
                                order.leave(&(Reverse(ticket.band), id), ticket);
                            }
                            held.waiting = held.waiting.saturating_sub(1);
                        }
                    }
                    let deferred = booked.and_then(|room| {
                        let ages = room.entries().ages();
                        file.wake(admission, back.model, &room, ages, in_force, now);
                        file.deferred_for(admission, back.model, &room, in_force, now)
                            .map(|id| DeferredSeek(id, in_force, room))
                    });
                    (deferred, None)
                }
                Some(lent) => {
                    rooms.refresh_unobservable_limits(lent);
                    File::hand_owed_of(lent, |handed, ages| {
                        file.wake(admission, back.model, handed, ages, in_force, now);
                    });
                    let ages = lent.hold().entries.ages();
                    file.wake(admission, back.model, lent, ages, in_force, now);
                    let deferred_lent = file
                        .deferred_for(admission, back.model, lent, in_force, now)
                        .map(|id| DeferredSeek(id, in_force, lent));
                    (None, deferred_lent)
                }
            }
        };
        self.seek_deferred(deferred_room, now);
        self.seek_deferred(deferred_lent, now);
    }

    /// The charge of the request that ticket `id` was filed for, by a
    /// put-back, was trued up ahead of that filing: a good end of the run
    /// that was put out came first. The ticket says so in the place of the
    /// document that charged it ([`TRUED_UP`]), and its turn takes no word
    /// of a charge. Made again as a word that takes alone, the turn's word
    /// took what the second run used beyond its size, on top of a charge
    /// that the first run's end had settled.
    #[cold]
    #[inline(never)]
    pub(crate) fn trued(&self, id: u64) {
        if let Some(ticket) = self.file.lock().tickets.get_mut(&id) {
            ticket.under = TRUED_UP;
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
    /// asks again under the document in force, until an ask is taken
    /// ([`InProcess::untaken`]): a ticket left on file there would stand
    /// ahead of every waiting ticket of its queue, with nobody to take
    /// its turn.
    pub(crate) fn give_up_untaken(&self, id: u64, rooms: &impl Rooms, now: Instant) -> bool {
        let deferred = {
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
                    Stands::Waiting | Stands::Turned(..) | Stands::Asked(..) => {
                        !ticket.waiter.taken.load(Ordering::Acquire)
                    }
                    Stands::Closed => false,
                }
            };
            if file.tickets.get(&id).is_some_and(untaken) {
                file.leave(id).and_then(|(mut ticket, emptied)| {
                    ticket.counts = Counts::Nothing;
                    file.left(&ticket, emptied, (TicketEnd::Client, now), rooms, now)
                })
            } else {
                None
            }
        };
        self.seek_deferred(deferred, now);
        true
    }

    /// What the host of ticket `id` waits on; `None` if the ticket left the file.
    pub(crate) fn waiter(&self, id: u64) -> Option<Arc<Waiter>> {
        let file = self.file.lock();
        file.tickets
            .get(&id)
            .map(|ticket| Arc::clone(&ticket.waiter))
    }

    fn held_still(id: u64, deadline: Instant, now: Instant) -> Admitted {
        let left = deadline.saturating_duration_since(now);
        Admitted::Held {
            id,
            max_wait_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
            filed: false,
        }
    }

    /// Resolves a returning request's own active ticket (`Waiting`, `Asked`, or `Turned`)
    /// ahead of sizing; returns `None` when the request states no live own ticket.
    #[cold]
    #[inline(never)]
    pub(crate) fn take_ticket(
        &self,
        asked: &Asked<'_>,
        room: &dyn Room,
        rooms: &impl Rooms,
        now: Instant,
    ) -> Option<(Admitted, bool)> {
        let id = asked.ticket?;
        #[cfg(test)]
        tests::run_at_the_file();
        let mut locked = self.file.lock();
        let file = &mut *locked;
        if rooms.number() < file.under || of_an_older_term(asked.minted_under, file.led) {
            return Some((Admitted::Passed { booked: None }, false));
        }
        let (plan, named, deadline, stands) = {
            let ticket = file.tickets.get(&id)?;
            if ticket.gateway != asked.gateway || ticket.stands == Stands::Closed {
                return None;
            }
            let plan = *ticket.model == *asked.model && ticket.pools == asked.pools;
            let named = *ticket.admission == *asked.admission;
            (plan, named, ticket.waiter.deadline, ticket.stands)
        };
        if !plan {
            return None;
        }
        match stands {
            Stands::Waiting if named => Some((Self::held_still(id, deadline, now), false)),
            Stands::Asked(_) if named => {
                let lent = rooms.number();
                file.rearm_asked(id, room);
                let seeker = file.claim_deferred_seek(id, lent, room, now);
                drop(locked);
                if let Some(seeker) = seeker {
                    self.seek_with(id, lent, room, seeker, now);
                }
                Some((Self::held_still(id, deadline, now), false))
            }
            Stands::Turned(..) => {
                let (ticket, emptied) = file.leave(id)?;
                let on = room.number();
                let booked = match ticket.stands {
                    Stands::Turned(_, booked) if booked.room() == Some(on) => {
                        Some(booked.is_aged())
                    }
                    _ => None,
                };
                if let Some(aged) = booked {
                    ticket.taken_up(room, now, asked.seed);
                    let booked = Some((ticket.part, ticket.pools));
                    file.spare_waiters.keep(ticket.waiter);
                    return Some((Admitted::Passed { booked }, aged));
                }
                let deferred = file.left(&ticket, emptied, (TicketEnd::Turn, now), rooms, now);
                file.spare_waiters.keep(ticket.waiter);
                drop(locked);
                self.seek_deferred(deferred, now);
                Some((Admitted::Passed { booked: None }, false))
            }
            Stands::Waiting | Stands::Asked(_) | Stands::Closed => None,
        }
    }

    /// The room on which ticket `id` holds an aged booking for `gateway`, if any.
    pub(super) fn reserved_room(&self, id: u64, gateway: GatewayId) -> Option<u64> {
        let file = self.file.lock();
        let ticket = file.tickets.get(&id)?;
        let Stands::Turned(_, booked) = ticket.stands else {
            return None;
        };
        booked.aged_room().filter(|_| ticket.gateway == gateway)
    }

    /// A granted ticket, or an unlisted-pool wake still under `admission`, was charged on issue.
    pub(crate) fn local_charged(
        &self,
        id: u64,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<(u64, u32)> {
        let file = self.file.lock();
        let ticket = file.tickets.get(&id)?;
        let stands = match ticket.stands {
            Stands::Turned(..) => true,
            Stands::Asked(..) => *ticket.admission == *admission,
            Stands::Waiting | Stands::Closed => false,
        };
        let own = stands && *ticket.model == *model && ticket.pools == pools;
        own.then_some((ticket.under, ticket.charged_cached))
    }

    /// A granted ticket was charged on issue, even if the spec has changed.
    #[cfg(test)]
    pub(crate) fn turned_for(&self, id: u64, model: &str, pools: u8) -> bool {
        self.turned_under(id, model, pools).is_some()
    }

    /// [`Self::turned_for`], returning the number of the spec that issued the ticket
    /// ([`Rooms::number`]), whose limits charged the request. A turn under that spec is trued
    /// up both ways. After a spec change the end only charges use beyond the request's size and
    /// gives nothing back: a limit may have started to count tokens since the charge.
    /// A put-back's ticket whose charge was trued up states [`TRUED_UP`]: its turn takes no word.
    #[cfg(test)]
    pub(crate) fn turned_under(&self, id: u64, model: &str, pools: u8) -> Option<u64> {
        self.turned_charged(id, model, pools)
            .map(|(under, _)| under)
    }

    /// [`Self::turned_under`], with the tokens the limits charged the request as cached
    /// ([`Self::charged_cached`]), so the turn's end corrects each input budget by what the
    /// request was charged.
    #[cfg(test)]
    pub(crate) fn turned_charged(&self, id: u64, model: &str, pools: u8) -> Option<(u64, u32)> {
        let file = self.file.lock();
        let ticket = file.tickets.get(&id)?;
        let own = matches!(ticket.stands, Stands::Turned(..))
            && *ticket.model == *model
            && ticket.pools == pools;
        own.then_some((ticket.under, ticket.charged_cached))
    }

    /// Records on ticket `id` the `cached` tokens the limits charged its request as cached,
    /// where the decision that issued it charged by an estimate, or by a put-back's filing for a
    /// run that ended good with no count before it. Read at the turn
    /// ([`Self::local_charged`]). Ignored for a ticket no longer on file.
    pub(crate) fn charged_cached(&self, id: u64, cached: u32) {
        let mut file = self.file.lock();
        if let Some(ticket) = file.tickets.get_mut(&id) {
            ticket.charged_cached = cached;
        }
    }

    /// Clears and returns the cached-token estimate kept on ticket `id`
    /// ([`Self::charged_cached`]), or `None` if the ticket is no longer on file.
    pub(crate) fn take_charged_cached(&self, id: u64) -> Option<u32> {
        let mut file = self.file.lock();
        let ticket = file.tickets.get_mut(&id)?;
        Some(std::mem::replace(&mut ticket.charged_cached, 0))
    }

    /// Whether ticket `id` is the own ticket of a request `gateway` asks its controller for, as
    /// [`Self::admit`] reads a stated ticket: `gateway` holds it, it is of `model` and `pools`,
    /// and it is granted (under any admission) or still waits under `admission`. So is one a take
    /// of the lead dropped, read the same way from its record ([`ChargedHere`]). Read without
    /// taking anything. The limits step asks it first: such a request was charged when it took
    /// the ticket, and any other is a new arrival to the limits, as in [`Self::admit`].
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

    /// [`Self::own_for`], returning the number of the spec that issued the ticket, as
    /// [`Self::local_charged`] does for a ticket the engine's own call carried, and the word of
    /// the ask that filed it. The thread keeps what it found for the request's filing ([`found`]).
    pub(crate) fn own_under(
        &self,
        id: u64,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<(u64, u64)> {
        let file = self.file.lock();
        let Some(ticket) = file.tickets.get(&id) else {
            let own = file
                .charged_here
                .under(id, gateway, admission, model, pools);
            found::keep(gateway, id, own);
            return own;
        };
        let plan = *ticket.model == *model && ticket.pools == pools;
        let stands = match ticket.stands {
            Stands::Turned(..) => true,
            Stands::Waiting | Stands::Asked(..) => *ticket.admission == *admission,
            Stands::Closed => false,
        };
        let own = (ticket.gateway == gateway && plan && stands)
            .then_some((ticket.under, ticket.filed_under));
        found::keep(gateway, id, own);
        own
    }

    /// The count ticket `id` kept from its request's first call ([`Asked::held_blocks`]). The
    /// ask that hands the ticket back states it instead of a new estimate, so its match finds
    /// the binding the first call found. Read before the request's binding, without taking
    /// anything, if the ticket is the request's as [`Self::admit`] reads one: `gateway` holds
    /// it, the close did not end it, and it is of `model` (pools and admission depend on the
    /// binding).
    ///
    /// Zero if the first call took no estimate: under a spec applied since that matches by the
    /// estimate, the request then counts as wholly uncached at its turn. `None` for any other
    /// ticket or one no longer on file, unless a take of the lead dropped it ([`ChargedHere`]):
    /// the ask takes its own estimate.
    pub(crate) fn held_blocks(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u16> {
        let file = self.file.lock();
        let Some(ticket) = file.tickets.get(&id) else {
            return file.charged_here.held_blocks(id, gateway, model);
        };
        let theirs = ticket.gateway == gateway && ticket.stands != Stands::Closed;
        (theirs && *ticket.model == *model).then_some(ticket.held_blocks)
    }

    /// The host gives ticket `id` up, in any state: its client left, or the host no longer
    /// places the granted request. Returns `false` if lent a spec older than the spec in
    /// force so the caller can retry under the active spec; removes nothing then.
    pub(crate) fn give_up(&self, id: u64, rooms: &impl Rooms, now: Instant) -> bool {
        #[cfg(test)]
        tests::run_at_the_file();
        let deferred = {
            let mut file = self.file.lock();
            if rooms.number() < file.under {
                return false;
            }
            file.leave(id).and_then(|(ticket, emptied)| {
                let deferred = file.left(&ticket, emptied, (TicketEnd::Client, now), rooms, now);
                file.spare_waiters.keep(ticket.waiter);
                deferred
            })
        };
        self.seek_deferred(deferred, now);
        true
    }

    /// [`Self::give_up`] for the gateway `by`, under a controller: another gateway's ticket
    /// stays. `false` if the call was lent an older spec: it removes nothing, and the caller
    /// asks once more under the spec in force.
    #[cfg(feature = "controller")]
    pub(crate) fn give_up_of(
        &self,
        by: GatewayId,
        id: u64,
        rooms: &impl Rooms,
        now: Instant,
    ) -> bool {
        let deferred = {
            let mut file = self.file.lock();
            if rooms.number() < file.under {
                return false;
            }
            let own = |ticket: &Ticket| ticket.gateway == by;
            if file.tickets.get(&id).is_some_and(own) {
                file.leave(id).and_then(|(ticket, emptied)| {
                    let deferred =
                        file.left(&ticket, emptied, (TicketEnd::Client, now), rooms, now);
                    file.spare_waiters.keep(ticket.waiter);
                    deferred
                })
            } else {
                file.charged_here.release(id, by, rooms, now);
                None
            }
        };
        self.seek_deferred(deferred, now);
        true
    }

    /// The turn list of `gateway`'s tickets, taken by a starting controller session. Every
    /// granted ticket of the gateway missing from the list is listed again, in turn order: an
    /// earlier session may have taken a turn its stream never sent, and nothing else sends it
    /// again. A local ticket is listed nowhere.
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

    /// The controller let `gateway` go: every ticket it holds leaves the file, in any state,
    /// as given up ([`TicketEnd::Client`]); a booked turn is released and each order a ticket
    /// left is woken. Then its turn list goes.
    ///
    /// `false` if the call was lent an older spec: it removes nothing, as
    /// [`Self::give_up`], and the caller asks once more under the spec in force.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn let_go(&self, gateway: GatewayId, rooms: &impl Rooms, now: Instant) -> bool {
        let deferred = {
            let mut file = self.file.lock();
            if rooms.number() < file.under {
                return false;
            }
            let gone = file.held_by(gateway);
            file.charged_here.release_all(gateway, rooms, now);
            let deferred = file.leave_as_given_up(gone, rooms, now);
            // The list goes last: a leaving ticket can give the next turn to another of the
            // gateway's tickets, which stays listed until it leaves too.
            file.turned.remove(&gateway);
            deferred
        };
        self.seek_all(deferred, now);
        true
    }

    /// [`Self::let_go`] for a gateway that stays: a session says the gateway holds nothing, as
    /// a process restarted under its name does. Its tickets are of requests that are gone, and
    /// each leaves as given up. The turn list stays; each leaving ticket takes its own entry
    /// off it ([`File::leave`]), and later turns reach any session of the gateway through it
    /// ([`Self::turned_of`]).
    ///
    /// `replaced` says whether a newer session replaced the one that said so; then nothing is
    /// removed. It is checked under the lock, after reading the gateway's tickets and before
    /// any leaves, so no ticket of the newer session leaves here.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn let_go_unless(
        &self,
        gateway: GatewayId,
        rooms: &impl Rooms,
        now: Instant,
        replaced: impl FnOnce() -> bool,
    ) -> bool {
        let deferred = {
            let mut file = self.file.lock();
            if rooms.number() < file.under {
                return false;
            }
            let gone = file.held_by(gateway);
            if replaced() {
                return true;
            }
            file.charged_here.release_all(gateway, rooms, now);
            file.leave_as_given_up(gone, rooms, now)
        };
        self.seek_all(deferred, now);
        true
    }

    /// A take of the lead: every ticket leaves as given up on a replica that never led, and
    /// counts no end here. What each paid on this replica's counters is kept, and its end is
    /// counted once, by how its request goes on ([`ChargedHere`]). A decision of a term
    /// below `led`, the controller's word of the take, files no ticket after it. `false` as
    /// [`Self::let_go`].
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn lead_taken(&self, rooms: &impl Rooms, led: u64, now: Instant) -> bool {
        let mut locked = self.file.lock();
        let file = &mut *locked;
        if rooms.number() < file.under {
            return false;
        }
        file.led = file.led.max(led);
        file.charged_here.keep(&file.tickets, rooms, now);
        file.leave_all(rooms, now);
        true
    }

    /// Ticket `id` reached its timeout: it leaves the file, and the answer is its refusal's
    /// retry hint, from the terms in force (or those it was issued under, where its room is
    /// gone). `None` if it no longer waits: its turn came first, or it left.
    pub(crate) fn waited(&self, id: u64, rooms: &impl Rooms, now: Instant) -> Option<u16> {
        let (hint, deferred) = {
            let mut file = self.file.lock();
            if file.tickets.get(&id)?.stands != Stands::Waiting {
                return None;
            }
            let (ticket, emptied) = file.leave(id)?;
            let end = (TicketEnd::Waited, ticket.waiter.deadline);
            let deferred = file.left(&ticket, emptied, end, rooms, now);
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            let terms = room.map_or(ticket.waiter.terms, |room| room.terms());
            (terms.hint(ticket.waiter.seed), deferred)
        };
        self.seek_deferred(deferred, now);
        Some(hint)
    }

    /// Closes the step: every waiting ticket ends, with its retry hint, and no ticket is issued
    /// after. Returns how many ended at the first close; a later close returns `None`. Every
    /// ticket on file is counted here as closed, a granted turn not yet taken up too, so its
    /// later give-up or take-up counts nothing. A ticket the spec no longer queues is counted
    /// under its admission's name ([`Rooms::unheld`]). Granted turns stay on file.
    pub(crate) fn close(&self, rooms: &impl Rooms, now: Instant) -> Option<usize> {
        let mut file = self.file.lock();
        let file = &mut *file;
        let first = !file.closed;
        file.closed = true;
        let mut ended = 0;
        for (&id, ticket) in &mut file.tickets {
            if ticket.stands == Stands::Closed {
                continue;
            }
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            match &room {
                Some(room) => ticket.ended(room, TicketEnd::Closed, now),
                None if ticket.counts != Counts::Nothing => {
                    let waited = ticket.waited(now);
                    rooms.unheld(&ticket.admission, ticket.stated, TicketEnd::Closed, waited);
                }
                None => {}
            }
            ticket.counts = Counts::Nothing;
            if ticket.stands.in_order() {
                File::untell(&file.turned, ticket, id);
                let terms = room.map_or(ticket.waiter.terms, |room| room.terms());
                let hint = u32::from(terms.hint(ticket.waiter.seed));
                ticket.stands = Stands::Closed;
                ticket.waiter.end(CLOSED | hint << 8);
                ended += 1;
            }
        }
        file.each_order(rooms, |_, _, _, room| {
            if let Some(room) = room {
                room.waits(false);
            }
        });
        for held in file.held.values_mut() {
            held.waiting = 0;
        }
        file.keep_waiting();
        first.then_some(ended)
    }

    /// Takes the file's lock for a later spec's push ([`Pushing`]), ahead of that spec's store.
    /// Between the store and the push no request of the spec files a ticket and no order is
    /// woken: a call that takes the lock there waits for the push.
    pub(crate) fn pushing(&self) -> Pushing<'_> {
        Pushing(self.file.lock())
    }

    /// A later spec is in force. A ticket keeps its place if that spec's admission of its name
    /// still queues its stated band for its model; the new load limits then decide its turn.
    /// If the spec gives the band another queue, a waiting ticket is refiled there by its
    /// arrival ([`Order::refiled`]). The new load limits count no worker until a request asks
    /// for the model's list, so one such ticket per pass is woken while keeping its place to
    /// lend the list and be judged against it ([`Room::unlisted`]). Any other waiting ticket gets
    /// its turn at once, with nothing booked: the new spec decides its request without holding it.
    /// A turn booked under the old spec keeps naming the old room, so its booking is never
    /// released on, or handed over from, the new load limits ([`Stands::Turned`]). Orders are
    /// woken on the new spec's rooms from here ([`File::under`]).
    ///
    /// The end of a ticket the new spec no longer queues is counted here, as a turn (aged if
    /// it came starved), under its admission's name ([`Rooms::unheld`]); a later hand-back
    /// counts nothing. So is the end of a ticket a take of the lead dropped ([`ChargedHere`]).
    ///
    /// A ticket that keeps its place reads [`Room::sought`] again for its stated band: whether
    /// its request may be listed for eviction ([`Counts::Listed`]). An aged ticket, and one
    /// whose end was counted, keep their state, and a put-back's ticket is never listed
    /// ([`put_back`]). `file` is held by the caller ([`Self::pushing`]).
    fn applied(file: &mut File, rooms: &impl Rooms, now: Instant) {
        file.under = file.under.max(rooms.number());
        // The waiting tickets that change bands, by their orders: each order takes its own at once.
        let mut moves: FxHashMap<(Arc<str>, Arc<str>), Vec<Move>> = FxHashMap::default();
        for (&id, ticket) in &mut file.tickets {
            if ticket.stands == Stands::Closed {
                continue;
            }
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            if let Some(room) = room.filter(|room| room.holds(ticket.stated)) {
                if matches!(ticket.counts, Counts::End | Counts::Listed) && !put_back(id) {
                    let (listed, _) = room.sought(ticket.stated);
                    ticket.listed(listed);
                }
                // The later document may give the request's number another
                // queue: a ticket that waits is filed under that one, and
                // stands there by its arrival.
                let queue = room.entries().queue_of(ticket.stated);
                if queue != ticket.band && ticket.stands.in_order() {
                    let listed = File::untell(&file.turned, ticket, id);
                    let order = moves.entry((ticket.admission.clone(), ticket.model.clone()));
                    order.or_default().push((ticket.band, id, queue));
                    ticket.band = queue;
                    if listed {
                        File::tell(&mut file.turned, ticket, id);
                    }
                }
                continue;
            }
            if ticket.counts != Counts::Nothing {
                let (end, waited) = (ticket.counted_as(TicketEnd::Turn), ticket.waited(now));
                rooms.unheld(&ticket.admission, ticket.stated, end, waited);
                ticket.counts = Counts::Nothing;
            }
            if ticket.stands.in_order() {
                File::grant(&mut file.turned, ticket, id, now, TurnBooked::None);
            }
        }
        for ((admission, model), moves) in moves {
            let held = file.held.get_mut(&admission);
            let order = held.and_then(|held| held.orders.get_mut(&model));
            debug_assert!(order.is_some(), "a waiting ticket's order stands");
            if let Some(order) = order {
                order.refiled(moves, &file.tickets);
            }
        }
        let tickets = &file.tickets;
        for held in file.held.values_mut() {
            for order in held.orders.values_mut() {
                let left = u32::try_from(order.keep_waiting(tickets)).unwrap_or(u32::MAX);
                held.waiting = held.waiting.saturating_sub(left);
            }
        }
        file.charged_here.applied(rooms, now);
        file.sized_again(rooms);
        let _ = file.wake_all(rooms, now);
    }

    /// A load report landed, so capacity may have opened: every order with a ticket is woken
    /// on the room in force. An empty file is read and left.
    pub(crate) fn reported(&self, rooms: &impl Rooms, now: Instant) {
        #[cfg(test)]
        tests::run_at_the_file();
        let deferred = {
            let mut file = self.file.lock();
            if file.tickets.is_empty() {
                return;
            }
            file.wake_all(rooms, now)
        };
        self.seek_all(deferred, now);
    }

    /// The upkeep pass, once a second. A turn not taken up within a lease's dispatch deadline
    /// ([`DISPATCH_TTL`]) ends as abandoned, with its booking; a ticket nobody waited on ends
    /// that long after its timeout. Owed rooms are then handed on ([`File::hand_owed`]) and
    /// every order is woken, since no load-limit event fires on time alone. A pass lent an
    /// older spec changes nothing.
    pub(crate) fn sweep(&self, rooms: &impl Rooms, now: Instant) {
        let deferred = {
            let mut file = self.file.lock();
            file.charged_here.expire(rooms, now);
            if file.tickets.is_empty() || rooms.number() < file.under {
                return;
            }
            let stale = |ticket: &Ticket| {
                now.saturating_duration_since(ticket.stale_since()) >= DISPATCH_TTL
            };
            let gone: Vec<u64> = file
                .tickets
                .iter()
                .filter(|(_, ticket)| stale(ticket))
                .map(|(&id, _)| id)
                .collect();
            let mut deferred = Vec::new();
            for id in gone {
                if let Some((ticket, emptied)) = file.leave(id) {
                    let (end, until) = match ticket.stands {
                        Stands::Turned(..) => (TicketEnd::Abandoned, ticket.waiter.deadline),
                        Stands::Asked(at) => (TicketEnd::Abandoned, at.min(ticket.waiter.deadline)),
                        Stands::Waiting | Stands::Closed => {
                            (TicketEnd::Waited, ticket.waiter.deadline)
                        }
                    };
                    if let Some(seek) = file.left(&ticket, emptied, (end, until), rooms, now) {
                        if !deferred
                            .iter()
                            .any(|DeferredSeek(d_id, _, _)| *d_id == seek.0)
                        {
                            deferred.push(seek);
                        }
                    }
                    file.spare_waiters.keep(ticket.waiter);
                }
            }
            // A room that a request put out left owed goes to its order first.
            file.hand_owed(rooms, now);
            for seek in file.wake_all(rooms, now) {
                if !deferred
                    .iter()
                    .any(|DeferredSeek(d_id, _, _)| *d_id == seek.0)
                {
                    deferred.push(seek);
                }
            }
            // Drop candidates already turned or removed later in the same locked pass.
            deferred.retain(|DeferredSeek(id, _, _)| file.still_waiting(*id));
            deferred
        };
        self.seek_all(deferred, now);
    }

    /// The waiting tickets per admission, the count each cap bounds; granted tickets are not
    /// in it. Read under the file's lock, for a metrics scrape.
    pub(crate) fn waiting(&self) -> Vec<(Arc<str>, u32)> {
        let file = self.file.lock();
        let held = file.held.iter();
        held.map(|(admission, held)| (Arc::clone(admission), held.waiting))
            .collect()
    }
}

/// Ensures a leaving ticket's booked turn, unbook latch hold, and empty-order
/// `WAITS` flag are still released if a refresh on a custom unobservable worker
/// panics.
struct LeftCleanup<'a, R: Room> {
    room: &'a R,
    part: Part,
    pools: u8,
    unbook: bool,
    unbook_hold: bool,
    clear_waits: bool,
}

impl<R: Room> Drop for LeftCleanup<'_, R> {
    fn drop(&mut self) {
        let mut held = self.unbook_hold;
        if self.unbook {
            if !held {
                held = self.room.begin_unbook_hold();
            }
            #[cfg(test)]
            tests::run_at_the_left_cleanup_unbook();
            self.room.unbook(self.part, self.pools);
            if held {
                self.room.mark_unobservable_stale();
            }
        } else if held {
            self.room.mark_unobservable_stale();
        } else if self.clear_waits && self.room.begin_unbook_hold() {
            // Unwind during pre-refresh on a waiting ticket that emptied its
            // order: invalidate cached unobservable capacity before clearing
            // `WAITS` so stale `free` cannot reopen the latch.
            self.room.mark_unobservable_stale();
            self.room.end_unbook_hold();
        }
        if held {
            self.room.end_unbook_hold();
        }
        if self.clear_waits {
            self.room.waits(false);
        }
    }
}

/// The spec in force lends the load limits its engine keeps for an admission and a model,
/// where the admission enforces and the model's bindings name it. They are made at the
/// first ask, so a ticket of an older spec keeps its place; until a list of the model is
/// asked they count no worker.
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

    fn refresh_unobservable(&self, room: &Arc<LoadLimits>) {
        self.refresh_unobservable_limits(room);
    }

    fn refresh_unobservable_limits(&self, room: &LoadLimits) {
        if !room.needs_unobservable_recheck() {
            return;
        }
        if let Some(admitted) = self.spec.engine().admitted() {
            let _ = admitted.recheck_unobservable_in_flight(room);
        }
    }

    fn number(&self) -> u64 {
        // A request that names its profile is decided under a spec of its own number,
        // held beside the one in force: the file reads both as that one.
        self.thread_keeps_under
    }

    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
        if let Some(admitted) = self.spec.engine().admitted() {
            admitted.ticket_ended(admission, band, end, waited);
        }
    }
}

/// A host's wait on a ticket, from [`InProcess::turn_of`]. Dropped while it waits, polled
/// or not, it gives the ticket up, as when the client leaves.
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
    /// [`InProcess::turn`] for ticket `id`. The give-up guard is made at this call, not at the
    /// first poll, so a future dropped unpolled (a host whose other branch was ready first)
    /// still gives the ticket up. A ticket a controller issued waits here too, under the same
    /// guard: its waiter is the one its link notifies ([`Self::asked_waiter`]), and
    /// [`Self::asked_turned`] reads the end.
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
            // Move the whole guard into the future: naming only a field would move that
            // field and drop the guard when this call returns.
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
                    // Its turn came as its timeout ran out.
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

    /// [`InProcess::give_up`] for ticket `id`. A ticket a controller issued is given up at that
    /// controller, as abandoned. Retries under the current document if a push lands before lock.
    pub(super) fn given_up(&self, id: u64) {
        #[cfg(feature = "follower")]
        if self.asked_ended(id, Some(ReleaseReason::Abandoned)) {
            return;
        }
        let now = Instant::now();
        until_taken(|| self.tickets.give_up(id, &*self.in_force(), now));
    }

    /// Gives up ticket `id` for `gateway`: its `Released` names it to a controller, or the
    /// answer that minted it never left. Another gateway's ticket stays, and so does one no
    /// longer on file. If a spec change lands between this call's read of the spec and the
    /// file's lock, it asks once more under the spec in force.
    #[cfg(feature = "controller")]
    pub(crate) fn given_up_by(&self, gateway: GatewayId, id: u64) {
        let now = Instant::now();
        once_more(|| self.tickets.give_up_of(gateway, id, &*self.in_force(), now));
    }

    /// The turn list of `gateway`'s tickets, for its controller session
    /// ([`Tickets::turned_of`]).
    #[cfg(feature = "controller")]
    pub(crate) fn turned_of(&self, gateway: GatewayId) -> Arc<Turned> {
        self.tickets.turned_of(gateway)
    }

    /// Drops every ticket of `gateway`, which its controller let go ([`Tickets::let_go`]). Asks
    /// once more after a spec change, as [`Self::given_up_by`].
    #[cfg(feature = "controller")]
    pub(crate) fn let_go(&self, gateway: GatewayId) {
        let now = Instant::now();
        once_more(|| self.tickets.let_go(gateway, &*self.in_force(), now));
    }

    /// Drops every ticket of `gateway` after a session says it holds nothing
    /// ([`Tickets::let_go_unless`]), unless `replaced` says a newer session took over. Asks
    /// once more as [`Self::let_go`].
    #[cfg(feature = "controller")]
    pub(crate) fn let_go_unless(&self, gateway: GatewayId, replaced: impl Fn() -> bool) {
        let now = Instant::now();
        once_more(|| {
            self.tickets
                .let_go_unless(gateway, &*self.in_force(), now, &replaced)
        });
    }

    /// [`Tickets::lead_taken`], asked until one ask reads the spec in force.
    #[cfg(feature = "controller")]
    pub(crate) fn lead_taken(&self, led: u64) {
        let now = Instant::now();
        until_taken(|| self.tickets.lead_taken(&*self.in_force(), led, now));
    }

    /// [`InProcess::close_admission`]. The first close logs one line with the tickets it ended,
    /// if it ended any or the spec in force turns an admission on; later closes are silent.
    /// A ticket a controller issued ends at every close and is counted in that line.
    pub(super) fn close_tickets(&self) {
        let in_force = self.in_force();
        let own = self.tickets.close(&*in_force, Instant::now());
        // A controller's tickets end at every close; the first close counts them with the
        // engine's own.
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
        // Log where the counts of leases named for eviction ended.
        #[cfg(feature = "controller")]
        self.tickets.tries.say(None);
    }

    /// Counts `frames` frames a controller session sent, each naming one lease to evict
    /// ([`Tries`]).
    #[cfg(feature = "controller")]
    pub(crate) fn named_sent(&self, frames: usize) {
        let frames = u64::try_from(frames).unwrap_or(u64::MAX);
        self.tickets.tries.sent(frames);
    }

    /// The eviction counts ([`Tries`]): frames sent, requests evicted, tries lost.
    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn tries(&self) -> [u64; 3] {
        let [sent, put_out, lost, _] = self.tickets.tries.read();
        [sent, put_out, lost]
    }

    /// The names no frame carried ([`Tries`]).
    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn untold(&self) -> u64 {
        let [.., untold] = self.tickets.tries.read();
        untold
    }

    /// The upkeep's log of those counts: at most one line a minute, while a count moves
    /// ([`Tries::say`]).
    #[cfg(feature = "controller")]
    pub(super) fn say_tries(&self, now: Instant) {
        self.tickets.tries.say(Some(now));
    }
}

/// Calls `ask` once more if it returns `false` (it was lent an older spec); the second
/// call reads the spec in force.
#[cfg(feature = "controller")]
fn once_more(ask: impl Fn() -> bool) {
    if !ask() {
        ask();
    }
}

/// Asks `ask` until it answers that it was taken: each ask reads the
/// document in force anew. An ask is not taken where a push put a later
/// document in force between its read and the file's lock, so the asks
/// end with the pushes: the file hears of a document behind its store,
/// and the next read finds that one.
pub(super) fn until_taken(ask: impl Fn() -> bool) {
    while !ask() {}
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/tickets/tests.rs"]
pub(super) mod tests;
