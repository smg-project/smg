//! The wait queue of the admission step, in the engine's own process.
use std::{
    cell::Cell,
    cmp::Reverse,
    collections::BTreeSet,
    future::Future,
    ops::{Deref, DerefMut},
    sync::{
        atomic::{fence, AtomicBool, AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
#[cfg(feature = "controller")]
use std::{collections::VecDeque, sync::atomic::AtomicU64};

use parking_lot::{Mutex, MutexGuard};
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::sync::Notify;
use tracing::info;

pub(super) use self::{
    charged_here::{clear_taken_cached, pop_taken, push_taken},
    found::UNCHARGED,
};
/// Ticket removed by [`Tickets::admit_with_aged`]: optional booked-turn `(model, aged)`, ID, and `Paid` record.
pub(crate) type TakenTicket = (Option<(Arc<str>, bool)>, u64, Paid);
use self::{
    best_fit::BestFit,
    charged_here::{ChargedHere, Paid},
    first_fit::FirstFit,
    order::{AgedPace, Asks, Chooses, Key, Look, Move, Order, Starved, REACH},
    smallest_first::SmallestFirst,
    spare_waiters::SpareWaiters,
    tenant_fair::TenantFair,
};
use super::{document::InForce, put_out, unplaced::Turn, InProcess};
#[cfg(any(feature = "follower", feature = "controller"))]
use crate::tracking::lease::ReleaseReason;
use crate::{
    document::spec::QueueOrder,
    engine::{
        framework::{
            admission::{
                booked::Measure,
                put_out::{Carried, PutOut},
                BandEntries, BandTerms, DeferredPayloads, FirstPass, LoadDefer, LoadLimits, Part,
                TicketEnd, DECODES,
            },
            contained,
            limits::Charged,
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

const _: () = assert!(FirstFit::EVERY_TURN == BandTerms::every_turn(QueueOrder::FirstFit));
const _: () = assert!(BestFit::EVERY_TURN == BandTerms::every_turn(QueueOrder::BestFit));
const _: () =
    assert!(SmallestFirst::EVERY_TURN == BandTerms::every_turn(QueueOrder::SmallestFirst));
const _: () = assert!(TenantFair::EVERY_TURN == BandTerms::every_turn(QueueOrder::TenantFair));

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum FastBook {
    Booked,
    NoRoom,
    Dirty,
    Unsummarized,
}

impl FastBook {
    pub(crate) const fn from_booked(ok: bool) -> Self {
        if ok {
            Self::Booked
        } else {
            Self::NoRoom
        }
    }
}

pub(crate) trait Room {
    fn holds(&self, band: i32) -> bool;
    /// A starved ticket (`band` is `None`) skips the queue's `limit_percent` and the fit-a-worker
    /// test, even when a queue covers `i32::MAX`.
    fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool;
    /// Band-limited O(1) booking for arrivals without draining dirty summaries or scanning workers.
    fn book_fast(&self, part: Part, pools: u8, band: i32) -> FastBook {
        FastBook::from_booked(self.book(part, pools, Some(band)))
    }
    /// Band-limited booking using exact sizing summaries (never scanning workers); call unlocked.
    fn book_exact(&self, part: Part, pools: u8, band: i32) -> Option<bool> {
        Some(self.book(part, pools, Some(band)))
    }
    /// No default: a default `false` would silently turn `first-fit` into `fifo`.
    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool;
    /// Whether a returning booked turn still sees an open worker beyond the other turns out.
    /// Sized bands also check usable workers and any maintained exact pool summary.
    fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool;
    fn measure(&self, band: i32) -> Measure;
    /// Whether an arrival of `band` passes now: a worker of each pool has room beyond the
    /// turns out. It takes no turn. Before the first host count it can spend the one pass.
    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool;
    /// Ends a turn taken by [`Self::book`].
    fn unbook(&self, part: Part, pools: u8);
    fn unbook_quiet(&self, part: Part, pools: u8) {
        self.unbook(part, pools);
    }
    /// Keeps the latch and room capacity closed across an unobservable
    /// `candidate.in_flight` turn release until the post-unbook refresh completes.
    /// Returns `true` when paired [`Self::end_unbook_hold`] must run.
    fn begin_unbook_hold(&self) -> bool {
        false
    }
    fn end_unbook_hold(&self) {}
    fn defer_unbook(&self, part: Part, pools: u8, unbook: bool) {
        unbook.then(|| self.unbook_quiet(part, pools));
    }
    fn mark_unobservable_stale(&self) {}
    fn unbooking_closed(&self) -> bool {
        false
    }
    fn needs_unobservable_refresh(&self) -> bool {
        false
    }
    fn unstaffed(&self) -> bool;
    /// Reading clears it; the next pass of the load limits sets it again while it holds.
    fn unlisted(&self) -> bool;
    /// A number no other room of the process has: a turn records its room by it.
    fn number(&self) -> u64;
    fn waits(&self, any: bool);
    fn terms(&self) -> Terms;
    fn entries(&self) -> &BandEntries {
        &BandEntries::NONE
    }
    fn ended(&self, band: i32, end: TicketEnd, waited: Duration);
    /// Only an off-path caller may enable the open-pool scan. `band` is the ticket's stated band,
    /// and whether the ticket is starved.
    fn put_out_checked(&self, part: Part, pools: u8, band: (i32, bool), scan_open: bool) -> PutOut;
    /// Read without the file's lock: whether the request may be listed for eviction at its turn,
    /// and whether a listed request exists that it may evict.
    fn sought(&self, band: i32) -> (bool, bool);
    fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried);
    /// Each call consumes one owed room.
    fn owing(&self) -> Option<&LoadLimits>;
}

impl<P: Deref<Target: Room>> Room for P {
    fn holds(&self, band: i32) -> bool {
        (**self).holds(band)
    }

    fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        (**self).book(part, pools, band)
    }

    fn book_fast(&self, part: Part, pools: u8, band: i32) -> FastBook {
        (**self).book_fast(part, pools, band)
    }

    fn book_exact(&self, part: Part, pools: u8, band: i32) -> Option<bool> {
        (**self).book_exact(part, pools, band)
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        (**self).candidate(part, pools, band)
    }

    fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        (**self).turn_stands(part, pools, band)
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

    fn unbook_quiet(&self, part: Part, pools: u8) {
        (**self).unbook_quiet(part, pools);
    }

    fn begin_unbook_hold(&self) -> bool {
        (**self).begin_unbook_hold()
    }

    fn end_unbook_hold(&self) {
        (**self).end_unbook_hold();
    }

    fn defer_unbook(&self, part: Part, pools: u8, unbook: bool) {
        (**self).defer_unbook(part, pools, unbook);
    }

    fn mark_unobservable_stale(&self) {
        (**self).mark_unobservable_stale();
    }

    fn unbooking_closed(&self) -> bool {
        (**self).unbooking_closed()
    }

    fn needs_unobservable_refresh(&self) -> bool {
        (**self).needs_unobservable_refresh()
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

    fn put_out_checked(&self, part: Part, pools: u8, band: (i32, bool), scan_open: bool) -> PutOut {
        (**self).put_out_checked(part, pools, band, scan_open)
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

struct Handed<'r> {
    room: &'r LoadLimits,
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

    fn book_fast(&self, part: Part, pools: u8, band: i32) -> FastBook {
        if !self.left.get() {
            return FastBook::NoRoom;
        }
        let booked = Room::book_fast(self.room, part, pools, band);
        if booked == FastBook::Booked {
            self.left.set(false);
        }
        booked
    }

    fn book_exact(&self, part: Part, pools: u8, band: i32) -> Option<bool> {
        if !self.left.get() {
            return Some(false);
        }
        let booked = Room::book_exact(self.room, part, pools, band);
        if booked == Some(true) {
            self.left.set(false);
        }
        booked
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        self.left.get() && Room::candidate(self.room, part, pools, band)
    }

    fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        Room::turn_stands(self.room, part, pools, band)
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

    fn unbook_quiet(&self, part: Part, pools: u8) {
        Room::unbook_quiet(self.room, part, pools);
    }

    fn begin_unbook_hold(&self) -> bool {
        Room::begin_unbook_hold(self.room)
    }

    fn end_unbook_hold(&self) {
        Room::end_unbook_hold(self.room);
    }

    fn defer_unbook(&self, part: Part, pools: u8, unbook: bool) {
        Room::defer_unbook(self.room, part, pools, unbook);
    }

    fn mark_unobservable_stale(&self) {
        Room::mark_unobservable_stale(self.room);
    }

    fn unbooking_closed(&self) -> bool {
        Room::unbooking_closed(self.room)
    }

    fn needs_unobservable_refresh(&self) -> bool {
        Room::needs_unobservable_refresh(self.room)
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

    fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
        PutOut::None
    }

    fn sought(&self, _: i32) -> (bool, bool) {
        (false, false)
    }

    fn took_turn(&self, _: Part, _: u8, _: i32, _: Carried) {}

    fn owing(&self) -> Option<&LoadLimits> {
        None
    }
}

pub(crate) trait Rooms {
    type Room<'a>: Room
    where
        Self: 'a;

    fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<Self::Room<'a>>;
    fn needs_unobservable_refresh(&self, _room: &Self::Room<'_>) -> bool {
        false
    }
    fn refresh_unobservable(&self, _room: &Self::Room<'_>) {}
    fn refresh_unobservable_limits(&self, _room: &LoadLimits) {}
    fn refresh_stale_unobservable(&self, _refreshed: &mut FxHashSet<u64>) {}
    fn reads_in_flight(&self) -> bool {
        false
    }

    fn number(&self) -> u64;

    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Terms {
    pub queue_timeout: Duration,
    pub queue_size: u16,
    pub retry_after: (u16, u16),
}

impl Terms {
    /// Drawn by the request's seed, so requests refused together come back apart.
    pub(crate) fn hint(&self, seed: u64) -> u16 {
        let (min, max) = self.retry_after;
        let span = u64::from(max.saturating_sub(min)) + 1;
        min.saturating_add(u16::try_from(seed % span).unwrap_or(0))
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Asked<'a> {
    pub admission: &'a str,
    pub model: &'a str,
    pub band: i32,
    pub part: Part,
    pub pools: u8,
    pub seed: u64,
    /// Zero for no tenant.
    pub tenant: u64,
    pub ticket: Option<u64>,
    pub wait_left: Option<Duration>,
    pub minted_under: u64,
    pub holds: bool,
    pub gateway: GatewayId,
    pub held_tokens: u32,
}

/// Under a controller's term the count starts at `base` and wraps in the lower half; terms start at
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

const COUNT: u64 = (1 << LeaseId::MINTED_UNDER) - 1;

/// Set on a number a host under a controller mints itself, the ticket of a request whose first ask
/// got no answer; the engine's own file counts below it.
pub(super) const UNANSWERED: u64 = 1 << 62;

/// A put-back's number lacks this bit, so it sorts ahead of every arrival's ticket of its queue.
const ARRIVED: u64 = 1 << 61;

/// No host states this word, and no term is so low.
const PUT_BACK: u64 = 1;

/// Stated in place of the charging spec where a good end trued the charge up before the filing; no
/// spec bears the number.
pub(crate) const TRUED_UP: u64 = u64::MAX;

const fn put_back(id: u64) -> bool {
    id & (LeaseId::OWN | UNANSWERED | ARRIVED) == LeaseId::OWN
}

pub(super) const fn unanswered(id: u64) -> bool {
    let both = LeaseId::OWN | UNANSWERED;
    id & both == both
}

#[cfg(feature = "follower")]
pub(super) const fn engines(id: u64) -> bool {
    let both = LeaseId::OWN | UNANSWERED;
    id & both == LeaseId::OWN
}

const fn of_an_older_term(id: u64, word: u64) -> bool {
    word & LeaseId::OWN == 0 && id >> LeaseId::MINTED_UNDER != 0 && id < word
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admitted {
    /// `booked` is the part its turn booked, whatever size the request states now; the caller
    /// releases it.
    Passed {
        /// The booked part and its pools; `None` if nothing is booked.
        booked: Option<(Part, u8)>,
    },
    /// The caller releases `booked`, and counts it as an arrival unless the stated ticket is one
    /// its host minted or this replica counted it held already.
    Arrived {
        booked: Option<(Part, u8)>,
        returned: bool,
        listable: bool,
    },
    Held {
        id: u64,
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
        band_alone: bool,
        returned: bool,
    },
    Closed {
        retry_after_secs: u16,
        returned: bool,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PutBack<'a> {
    pub room: &'a LoadLimits,
    pub lent: Option<&'a LoadLimits>,
    pub model: &'a str,
    pub band: i32,
    pub part: Part,
    pub pools: u8,
    pub carried: Carried,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Back {
    Filed {
        id: u64,
        max_wait_micros: u32,
    },
    Refused,
    /// The call was lent an earlier document than the file last heard put in force: its caller asks
    /// again under the document in force, until an ask is taken.
    Earlier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    Now,
    Closed {
        retry_after_secs: u16,
    },
    Expired {
        retry_after_secs: u16,
    },
    /// Its longest wait passed.
    Late,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Waited {
    Hint(u16),
    Gone,
    Earlier,
}

const NOW: u32 = 1;
/// Waiter state: close or deferred expiry ended the wait; the retry hint sits above the low byte.
const CLOSED: u32 = 2;
const EXPIRED: u32 = 3;

#[derive(Debug)]
pub(crate) struct Waiter {
    end: AtomicU32,
    wake: Notify,
    deadline: Instant,
    seed: u64,
    terms: Terms,
    taken: AtomicBool,
}

impl Waiter {
    fn mark(&self, word: u32) {
        self.end.store(word, Ordering::Release);
    }

    #[cfg(feature = "follower")]
    fn mark_closed(&self) -> bool {
        let word = CLOSED | u32::from(self.hint()) << 8;
        self.end
            .compare_exchange(0, word, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn take(&self) {
        self.taken.store(true, Ordering::Release);
    }

    #[cfg(feature = "follower")]
    pub(crate) fn mark_turned(&self) -> bool {
        self.end
            .compare_exchange(0, NOW, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    #[cfg(feature = "follower")]
    pub(crate) fn notify(&self) {
        self.wake.notify_one();
    }

    /// The controller that issued the ticket granted its turn. `false` if the wait had already
    /// ended: this waiter takes no turn, and the earlier end is kept.
    #[cfg(feature = "follower")]
    pub(crate) fn turned(&self) -> bool {
        let waited = self.mark_turned();
        if waited {
            self.notify();
        }
        waited
    }

    fn read(&self) -> Option<Wait> {
        let word = self.end.load(Ordering::Acquire);
        let retry_after_secs = u16::try_from(word >> 8).unwrap_or(u16::MAX);
        match word & 0xff {
            0 => None,
            NOW => Some(Wait::Now),
            CLOSED => Some(Wait::Closed { retry_after_secs }),
            _ => Some(Wait::Expired { retry_after_secs }),
        }
    }

    pub(crate) fn hint(&self) -> u16 {
        self.terms.hint(self.seed)
    }

    /// Arms a timer on the runtime it is polled in.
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

type Place = (Instant, Reverse<i32>, u64);

#[derive(Debug)]
struct WakeSlot {
    #[cfg(any(test, feature = "controller"))]
    session: u64,
    wake: Arc<Notify>,
}

impl Default for WakeSlot {
    fn default() -> Self {
        Self {
            #[cfg(any(test, feature = "controller"))]
            session: 0,
            wake: Arc::new(Notify::new()),
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct Turned {
    tickets: Mutex<BTreeSet<Place>>,
    #[cfg(feature = "controller")]
    named: Mutex<VecDeque<u64>>,
    #[cfg(feature = "controller")]
    any_named: AtomicBool,
    wake: Mutex<WakeSlot>,
}

/// The most leases waiting named for one session ([`Turned::name`]). A lease named past
/// this reaches nobody: its request runs on, and the arrival waits on its ticket.
#[cfg(feature = "controller")]
const NAMED_MOST: usize = 1_024;

impl Turned {
    fn list(&self, place: Place) {
        self.tickets.lock().insert(place);
    }

    #[cfg(feature = "controller")]
    fn name(&self, lease: u64) -> bool {
        let mut named = self.named.lock();
        let takes = named.len() < NAMED_MOST;
        if takes {
            named.push_back(lease);
            self.any_named.store(true, Ordering::Release);
        }
        takes
    }

    /// With nothing named this takes no lock; a lease named after that read notifies again, so the
    /// next wake takes it.
    #[cfg(feature = "controller")]
    pub(crate) fn take_named(&self) -> Vec<u64> {
        if !self.any_named.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut named = self.named.lock();
        self.any_named.store(false, Ordering::Release);
        std::mem::take(&mut *named).into()
    }

    /// How many leases stand named. With none this takes no lock.
    #[cfg(feature = "controller")]
    pub(crate) fn named_now(&self) -> usize {
        if self.any_named.load(Ordering::Acquire) {
            self.named.lock().len()
        } else {
            0
        }
    }

    /// `handed_on` is checked under the list's lock, so a replaced session takes no lease that was
    /// named behind its replacement.
    #[cfg(feature = "controller")]
    pub(crate) fn next_named_unless(&self, handed_on: impl FnOnce() -> bool) -> Option<u64> {
        let mut named = self.named.lock();
        if handed_on() {
            return None;
        }
        let next = named.pop_front();
        self.any_named.store(!named.is_empty(), Ordering::Release);
        next
    }

    /// Call under `Tickets::file` after listing the work it wakes for: `attach_turned` swaps the
    /// notifier and re-checks standing work under that lock, so no wake read here is lost.
    fn wake(&self) -> Arc<Notify> {
        Arc::clone(&self.wake.lock().wake)
    }

    /// Installs a fresh notifier for a newer session so a superseded session parked on its own
    /// notifier cannot steal wakes meant for its successor.
    #[cfg(any(test, feature = "controller"))]
    fn attach(&self, session: u64) -> Option<Arc<Notify>> {
        let mut slot = self.wake.lock();
        if session <= slot.session {
            return None;
        }
        let wake = Arc::new(Notify::new());
        slot.session = session;
        slot.wake = Arc::clone(&wake);
        Some(wake)
    }

    #[cfg(test)]
    pub(crate) async fn told(&self) {
        self.wake().notified().await;
    }

    /// `handed_on` is checked under the list's lock, which a starting session takes to relist the
    /// granted turns, so a replaced session takes nothing the newer one listed.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn take_unless(&self, handed_on: impl FnOnce() -> bool) -> Option<Vec<u64>> {
        let mut listed = self.tickets.lock();
        if handed_on() {
            return None;
        }
        let taken = std::mem::take(&mut *listed);
        Some(taken.into_iter().map(|(.., id)| id).collect())
    }

    #[cfg(any(test, feature = "controller"))]
    fn also(&self, standing: impl IntoIterator<Item = Place>) -> bool {
        let mut listed = self.tickets.lock();
        listed.extend(standing);
        !listed.is_empty()
    }

    fn left(&self, place: Place) {
        self.tickets.lock().remove(&place);
    }

    #[cfg(any(test, feature = "controller"))]
    fn clear(&self) {
        self.tickets.lock().clear();
        #[cfg(feature = "controller")]
        let _ = self.take_named();
    }

    /// Notifies only while `wake` is still current; in production `turned_for_session` wakes an
    /// attached successor on its own notifier, so a superseded session never double-wakes it.
    #[cfg(feature = "controller")]
    pub(crate) fn again_for(&self, wake: &Arc<Notify>) {
        let current = self.wake();
        if Arc::ptr_eq(&current, wake) {
            current.notify_one();
        }
    }
}

#[derive(Debug)]
enum WakeOne {
    Waiter(Arc<Waiter>),
    Turned(Arc<Notify>),
    Orders(Arc<Notify>),
}

impl WakeOne {
    fn notify(self) {
        match self {
            Self::Waiter(waiter) => waiter.wake.notify_one(),
            Self::Turned(wake) | Self::Orders(wake) => wake.notify_one(),
        }
    }
}

#[derive(Debug, Default)]
enum WakesInner {
    #[default]
    None,
    One(WakeOne),
    Many(Vec<WakeOne>),
}

/// Dropping it notifies its waiters: a caller drops it only after releasing its own locks (such as
/// `telling` or `listed.lock_handoff()`), since a synchronous waker may take them again.
#[derive(Debug, Default)]
pub(crate) struct Wakes(WakesInner);

impl Wakes {
    #[inline(always)]
    fn is_empty(&self) -> bool {
        matches!(self.0, WakesInner::None)
    }

    #[cold]
    #[inline(never)]
    fn push(&mut self, next: WakeOne) {
        match &mut self.0 {
            WakesInner::None => self.0 = WakesInner::One(next),
            WakesInner::Many(list) => list.push(next),
            WakesInner::One(_) => {
                let WakesInner::One(prev) = std::mem::take(&mut self.0) else {
                    return;
                };
                self.0 = WakesInner::Many(vec![prev, next]);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn append(&mut self, mut other: Self) {
        match (std::mem::take(&mut other.0), &mut self.0) {
            (WakesInner::None, _) => {}
            (WakesInner::One(one), _) => self.push(one),
            (WakesInner::Many(list), WakesInner::None) => self.0 = WakesInner::Many(list),
            (WakesInner::Many(list), WakesInner::Many(own)) => own.extend(list),
            (WakesInner::Many(list), WakesInner::One(_)) => {
                list.into_iter().for_each(|one| self.push(one));
            }
        }
    }

    #[cfg(feature = "follower")]
    pub(super) fn push_waiter(&mut self, waiter: Arc<Waiter>) {
        self.push(WakeOne::Waiter(waiter));
    }

    #[cold]
    #[inline(never)]
    fn notify_cold(&mut self) {
        match std::mem::take(&mut self.0) {
            WakesInner::None => {}
            WakesInner::One(one) => {
                if std::thread::panicking() {
                    contained(|| one.notify());
                } else {
                    one.notify();
                }
            }
            WakesInner::Many(list) => {
                let mut first = None;
                for one in list {
                    if std::thread::panicking() || first.is_some() {
                        contained(|| one.notify());
                    } else {
                        first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            one.notify();
                        }))
                        .err();
                    }
                }
                if let Some(panic) = first {
                    std::panic::resume_unwind(panic);
                }
            }
        }
    }
}

impl Drop for Wakes {
    #[inline(always)]
    fn drop(&mut self) {
        if !self.is_empty() {
            self.notify_cold();
        }
    }
}

/// Bounds retained `Arc` keys across `File::unfile` between wakes; >64 falls back to a full scan.
const OWED_ORDERS_CAP: usize = 64;
type OwedOrders = FxHashSet<(Arc<str>, Arc<str>)>;
/// Bounds retained stale-room keys between wakes; >64 falls back to `refresh_stale_unobservable`.
type StaleRooms = FxHashSet<(Arc<str>, Arc<str>, u8)>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum WakeOrders {
    Reported,
    Woken,
    Deferred,
    All,
}

impl WakeOrders {
    fn off_path(self) -> bool {
        matches!(self, Self::Deferred | Self::All)
    }
}

#[derive(Debug, Default)]
struct Told {
    gateways: FxHashMap<GatewayId, Arc<Turned>>,
    wakes: Wakes,
    orders: Arc<Notify>,
    owed: OwedOrders,
    owed_all: bool,
    stale_rooms: StaleRooms,
    stale_all: bool,
    booked_turns: usize,
}

impl Told {
    fn defer_order(&mut self, order: &Order, tickets: &FxHashMap<u64, Ticket>) {
        if let Some(t) = order.first().and_then(|(_, id)| tickets.get(id)) {
            self.defer_ticket(t);
        }
    }

    fn defer_ticket(&mut self, t: &Ticket) {
        self.defer_key(&t.admission, &t.model);
    }

    fn defer_key(&mut self, admission: &Arc<str>, model: &Arc<str>) {
        let key = (Arc::clone(admission), Arc::clone(model));
        if !self.owed_all && self.owed.insert(key) && self.owed.len() > OWED_ORDERS_CAP {
            self.owed = OwedOrders::default();
            self.owed_all = true;
        }
        self.wakes.push(WakeOne::Orders(Arc::clone(&self.orders)));
    }

    fn defer_refresh(&mut self, admission: &Arc<str>, model: &Arc<str>, pools: u8) {
        self.defer_key(admission, model);
        let stale = (Arc::clone(admission), Arc::clone(model), pools);
        if !self.stale_all
            && self.stale_rooms.insert(stale)
            && self.stale_rooms.len() > OWED_ORDERS_CAP
        {
            (self.stale_rooms, self.stale_all) = (StaleRooms::default(), true);
        }
    }

    fn take_deferred(&mut self) -> Option<OwedOrders> {
        let all = std::mem::replace(&mut self.owed_all, false);
        let owed = std::mem::take(&mut self.owed);
        (!all).then_some(owed)
    }

    fn take_stale(&mut self) -> Option<StaleRooms> {
        let all = std::mem::replace(&mut self.stale_all, false);
        let rooms = std::mem::take(&mut self.stale_rooms);
        (!all).then_some(rooms)
    }

    fn has_stale(&self) -> bool {
        self.stale_all || !self.stale_rooms.is_empty()
    }
}

impl Deref for Told {
    type Target = FxHashMap<GatewayId, Arc<Turned>>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.gateways
    }
}

impl DerefMut for Told {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.gateways
    }
}

#[derive(Debug, Default)]
struct FileMutex(Mutex<File>, AtomicBool);

impl FileMutex {
    #[inline(always)]
    fn lock(&self) -> FileLock<'_> {
        FileLock(self.0.lock(), Wakes::default(), &self.1)
    }
}

/// Releases `File` before dropping `Wakes` so wakers never execute under `Tickets::file`.
/// Its drop says in the flag whether a ticket waits or a deferred stale-room refresh is pending;
/// `unlocked` leaves the flag to that drop.
#[derive(Debug)]
struct FileLock<'a>(MutexGuard<'a, File>, Wakes, &'a AtomicBool);

impl FileLock<'_> {
    fn into_wakes(mut self) -> Wakes {
        self.1.append(std::mem::take(&mut self.0.turned.wakes));
        std::mem::take(&mut self.1)
    }

    fn unlocked<T>(&mut self, f: impl FnOnce() -> T) -> T {
        if !self.0.turned.wakes.is_empty() {
            self.1.append(std::mem::take(&mut self.0.turned.wakes));
        }
        MutexGuard::unlocked(&mut self.0, f)
    }
}

impl Deref for FileLock<'_> {
    type Target = File;
    #[inline(always)]
    fn deref(&self) -> &File {
        &self.0
    }
}

impl DerefMut for FileLock<'_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut File {
        &mut self.0
    }
}

impl Drop for FileLock<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        if !self.0.turned.wakes.is_empty() {
            self.1.append(std::mem::take(&mut self.0.turned.wakes));
        }
        let waits = !self.0.held.is_empty() || self.0.turned.has_stale();
        self.2.store(waits, Ordering::Relaxed);
    }
}

pub(crate) enum TicketState {
    Continue,
    Reserved(u64),
    Held(u64, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnBooking {
    None,
    Room(u64),
    Aged(u64),
}

impl TurnBooking {
    const fn room(self) -> Option<u64> {
        match self {
            Self::None => None,
            Self::Room(on) | Self::Aged(on) => Some(on),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stands {
    Waiting,
    /// Granted at the instant. If the turn booked, its [`TurnBooking`] room (and whether it used
    /// aged headroom): the booking is handed to its request or released on that room only.
    Turned(Instant, TurnBooking),
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Counts {
    End,
    Aged,
    Nothing,
    Listed,
}

impl Counts {
    fn end_as(self, end: TicketEnd) -> TicketEnd {
        if self == Self::Aged && end == TicketEnd::Turn {
            TicketEnd::Aged
        } else {
            end
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seek {
    /// Fresh eligible waiter not yet attempted, re-queued stale turn (`waiter.taken`), or any
    /// ticket under a non-preempting spec.
    Idle,
    /// A restated ticket can reuse a previous leader's ID but must not inherit its seek.
    Ineligible,
    /// Holds or spent its one eviction attempt.
    Claimed,
    /// Armed for one eviction at the head after an unbook hold, a handoff or a deferred pool scan.
    Deferred,
}

/// What a ticket at its turn says of its request's charge: the spec that charged it, the part
/// charged as cached, `false` if it states [`UNCHARGED`], and the first charge.
pub(crate) type TurnCharge = (u64, u32, bool, Charged);

/// A candidate deferred preemption check collected under [`File`] without
/// consuming [`Seek::Deferred`]; each entry is revalidated and claimed under
/// [`File`] immediately before executing outside the file lock.
pub(super) struct DeferredSeek<R>(u64, u64, R);

type Seeker = (Part, u8, (i32, bool));

#[derive(Debug)]
struct Ticket {
    admission: Arc<str>,
    model: Arc<str>,
    band: i32,
    stated: i32,
    part: Part,
    pools: u8,
    gateway: GatewayId,
    stands: Stands,
    issued: Instant,
    ordered: Instant,
    under: u64,
    filed_under: u64,
    /// One byte: a larger record grows every entry of the file's map.
    counts: Counts,
    starved: bool,
    seek: Seek,
    /// Index count ahead of the binding; [`Self::charged_cached`] is the limits' share in the decision.
    held_tokens: u32,
    charged_cached: u32,
    /// The first charge, for its turn behind a pushed spec. [`Charged::NONE`] for a put-back and
    /// beside a [`Self::charged_cached`]: their turn there is given nothing back.
    charged: Charged,
    waiter: Arc<Waiter>,
}

impl Ticket {
    fn turn(&mut self, now: Instant, booked: TurnBooking) {
        self.stands = Stands::Turned(now, booked);
        self.waiter.mark(NOW);
    }

    fn booked_room(&self) -> Option<u64> {
        match self.stands {
            Stands::Turned(_, booked) => booked.room(),
            Stands::Waiting | Stands::Closed => None,
        }
    }

    fn counted_as(&self, end: TicketEnd) -> TicketEnd {
        self.counts.end_as(end)
    }

    fn aged(&self, entries: &BandEntries, now: Instant) -> bool {
        let entry = entries.ageing().find(|entry| entry.names(self.band));
        entry.is_some_and(|entry| {
            let threshold = Duration::from_millis(entry.starvation_threshold_ms.into());
            Starved::of((self.band, now, threshold)).at(self.issued)
        })
    }

    #[inline(always)]
    fn mark_aged_if(&mut self, check: bool, room: &dyn Room, now: Instant) {
        if check && room.entries().ages() {
            self.mark_aged(room, now);
        }
    }

    #[cold]
    #[inline(never)]
    fn mark_aged(&mut self, room: &dyn Room, now: Instant) {
        if self.aged(room.entries(), now) {
            (self.counts, self.starved) = (Counts::Aged, true);
        }
    }

    fn listed(&mut self, listed: bool) {
        self.counts = if listed && !self.starved {
            Counts::Listed
        } else {
            Counts::End
        };
    }

    fn stale_since(&self) -> Instant {
        match self.stands {
            Stands::Turned(at, _) => at,
            Stands::Waiting | Stands::Closed => self.waiter.deadline,
        }
    }

    fn waited(&self, until: Instant) -> Duration {
        let until = match self.stands {
            Stands::Turned(at, _) => at,
            Stands::Waiting | Stands::Closed => until,
        };
        until.saturating_duration_since(self.issued)
    }

    fn ended(&self, room: &(impl Room + ?Sized), end: TicketEnd, until: Instant) {
        if self.counts == Counts::End {
            room.ended(self.stated, end, self.waited(until));
        } else {
            self.ended_else(room, end, until);
        }
    }

    #[cold]
    #[inline(never)]
    fn ended_else(&self, room: &(impl Room + ?Sized), end: TicketEnd, until: Instant) {
        if self.counts == Counts::Aged {
            room.ended(self.stated, self.counted_as(end), self.waited(until));
        } else if self.counts == Counts::Listed {
            room.ended(self.stated, end, self.waited(until));
        }
    }

    fn taken_up(&self, room: &(impl Room + ?Sized), until: Instant, seed: u64) {
        if self.counts == Counts::End {
            room.ended(self.stated, TicketEnd::Turn, self.waited(until));
        } else {
            self.taken_up_else(room, until, seed);
        }
    }

    #[cold]
    #[inline(never)]
    fn taken_up_else(&self, room: &(impl Room + ?Sized), until: Instant, seed: u64) {
        self.ended_else(room, TicketEnd::Turn, until);
        if self.counts == Counts::Listed {
            let charged = self.filed_under != UNCHARGED;
            let carried = Carried {
                seed,
                waited: self.waited(until),
                held_tokens: self.held_tokens,
                under: Some(if charged { self.under } else { UNCHARGED }),
            };
            room.took_turn(self.part, self.pools, self.stated, carried);
        }
    }

    fn place(&self, id: u64) -> Option<Place> {
        match self.stands {
            Stands::Turned(at, _) => Some((at, Reverse(self.band), id)),
            Stands::Waiting | Stands::Closed => None,
        }
    }
}

#[derive(Debug, Default)]
struct Held {
    waiting: u32,
    oversized: bool,
    orders: FxHashMap<Arc<str>, Order>,
}

#[derive(Clone, Copy, Debug)]
enum OfEntry {
    Unnamed,
    Waits(u32),
    Full,
}

impl Held {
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

const SPARE_ORDERS_CAP: usize = 16;
const HELD_SHRINK_CAP: usize = 64;

/// Single-slot cache of empty shells from drained queues so an oscillating queue allocates nothing.
#[derive(Debug, Default)]
struct SpareHeld {
    admission: Option<Arc<str>>,
    model: Option<Arc<str>>,
    orders: Option<FxHashMap<Arc<str>, Order>>,
    arrivals: Option<BTreeSet<Key>>,
    rings: Option<Box<tenant_fair::Rings>>,
    by_size: Option<Box<smallest_first::BySize>>,
}

impl SpareHeld {
    fn take_name(slot: &mut Option<Arc<str>>, name: &str) -> Arc<str> {
        slot.take_if(|kept| **kept == *name)
            .unwrap_or_else(|| Arc::from(name))
    }

    fn keep_name_ref(slot: &mut Option<Arc<str>>, name: &Arc<str>) {
        if slot.as_ref().is_none_or(|kept| !Arc::ptr_eq(kept, name)) {
            *slot = Some(Arc::clone(name));
        }
    }

    fn keep_orders(&mut self, orders: FxHashMap<Arc<str>, Order>, oversized: bool) {
        if !oversized
            && self.orders.is_none()
            && orders.is_empty()
            && orders.capacity() <= SPARE_ORDERS_CAP
        {
            self.orders = Some(orders);
        }
    }

    fn keep_empty_order(&mut self, order: &mut Order) -> Option<Box<AgedPace>> {
        let aged = order.take_aged();
        let (arrivals, rings, by_size) = order.take_empty();
        if self.arrivals.is_none() {
            self.arrivals = Some(arrivals);
        }
        if let Some(mut rings) = rings {
            if self.rings.is_none() && rings.prepare_reuse() {
                self.rings = Some(rings);
            }
        }
        if let Some(by_size) = by_size {
            if self.by_size.is_none() && by_size.is_empty() {
                self.by_size = Some(by_size);
            }
        }
        aged
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

/// Retains drained orders' aged-bypass pacing until expiry or no booked turn can rejoin.
#[derive(Debug, Default)]
struct RetainedAged(FxHashMap<Arc<str>, FxHashMap<Arc<str>, Box<AgedPace>>>);

impl RetainedAged {
    fn keep(&mut self, adm: &Arc<str>, model: Arc<str>, pace: Box<AgedPace>, now: Option<Instant>) {
        if !pace.is_empty() && !now.is_some_and(|now| pace.expired(now)) {
            self.0
                .entry(Arc::clone(adm))
                .or_default()
                .insert(model, pace);
        }
    }

    fn take(&mut self, adm: &str, model: &str, now: Instant) -> Option<Box<AgedPace>> {
        let models = (!self.0.is_empty()).then(|| self.0.get_mut(adm))??;
        let pace = models.remove(model)?;
        models.is_empty().then(|| self.0.remove(adm));
        (!pace.expired(now)).then_some(pace)
    }

    fn contains(&self, adm: &str, model: &str) -> bool {
        self.0
            .get(adm)
            .is_some_and(|models| models.contains_key(model))
    }

    fn retain(&mut self, mut keep: impl FnMut(&str, &str, &mut AgedPace) -> bool) {
        self.0.retain(|adm, models| {
            models.retain(|model, pace| keep(adm, model, pace) && !pace.is_empty());
            !models.is_empty()
        });
    }
}

#[derive(Clone, Copy, Default)]
struct StarvedPass {
    done: bool,
    deferred: bool,
    can_age: bool,
    dirty_head: Option<(Reverse<i32>, u64, Part, u8)>,
}

struct StarvedAhead {
    band: i32,
    names: (Arc<str>, Arc<str>),
    of_entry: OfEntry,
    full: bool,
    first: Option<(Reverse<i32>, u64)>,
    deferred: bool,
}

#[derive(Debug, Default)]
struct File {
    first: FirstPass,
    closed: bool,
    /// The number of the spec in force: orders are woken only on its rooms, and a call lent an
    /// older spec takes no granted ticket off the file.
    under: u64,
    issued: u64,
    /// The ticket counter's random start under a controller's term ([`Tickets::under`]), below
    /// 2^31. The first 2^31 numbers of a file are in issue order.
    base: u64,
    tickets: FxHashMap<u64, Ticket>,
    held: FxHashMap<Arc<str>, Held>,
    retained_aged: RetainedAged,
    turned: Told,
    spare_waiters: SpareWaiters,
    spare_held: SpareHeld,
    charged_here: ChargedHere,
    led: u64,
}

impl File {
    fn drop_empty_held(
        held_map: &mut FxHashMap<Arc<str>, Held>,
        spare: &mut SpareHeld,
        admission: &str,
    ) {
        if let Some((admission, held)) = held_map.remove_entry(admission) {
            debug_assert_eq!(held.waiting, 0);
            spare.admission = Some(admission);
            spare.keep_orders(held.orders, held.oversized);
        }
    }

    fn drop_empty(&mut self, admission: &str, model: &str, now: Option<Instant>) {
        let Some(held) = self.held.get_mut(admission) else {
            return;
        };
        let mut retained = None;
        if let Some((model, mut order)) = held.orders.remove_entry(model) {
            if let Some(aged) = self.spare_held.keep_empty_order(&mut order) {
                self.spare_held.model = Some(Arc::clone(&model));
                retained = Some((model, aged));
            } else {
                self.spare_held.model = Some(model);
            }
        }
        let remove_held = held.orders.is_empty();
        if let Some((model, pace)) = retained.filter(|_| self.turned.booked_turns > 0) {
            if let Some((adm, _)) = self.held.get_key_value(admission) {
                self.retained_aged.keep(adm, model, pace, now);
            }
        }
        if remove_held {
            Self::drop_empty_held(&mut self.held, &mut self.spare_held, admission);
        }
    }

    fn clear_retained_if_idle(&mut self) {
        if self.turned.booked_turns == 0 {
            self.retained_aged.0.clear();
        }
    }

    fn unfile(&mut self, (admission, model): (&str, &str), (id, ticket): (u64, &Ticket)) -> bool {
        let mut emptied = false;
        if let Some(held) = self.held.get_mut(admission) {
            if let Some(order) = held.orders.get_mut(model) {
                order.leave(&(Reverse(ticket.band), id), ticket);
                emptied = order.is_empty();
            }
            held.waiting = held.waiting.saturating_sub(1);
        }
        if emptied {
            self.drop_empty(admission, model, None);
        }
        emptied
    }

    fn shrink_empty_held(&mut self) {
        if self.held.is_empty() && self.held.capacity() > HELD_SHRINK_CAP {
            self.held.shrink_to_fit();
        }
    }

    /// Nothing happens unless `lent` is the spec in force: a booking on an older spec's room would
    /// book load limits that are gone.
    fn wake(
        &mut self,
        admission: &str,
        model: &str,
        room: &dyn Room,
        passes: bool,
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
            passes,
            now,
        );
        if order.is_empty() {
            self.drop_empty(admission, model, Some(now));
        }
    }

    fn wake_order(
        tickets: &mut FxHashMap<u64, Ticket>,
        told: &mut Told,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        passes: bool,
        now: Instant,
    ) {
        let unstaffed = room.unstaffed();
        let unlisted = !unstaffed && !order.is_empty() && room.unlisted();
        if passes && !unstaffed && !unlisted && !order.is_empty() {
            let waiting = (&mut *order, &mut *waiting);
            if Self::starved::<true>(tickets, told, waiting, room, now) {
                return;
            }
        }
        if order.keeps_aside() {
            let waiting = (&mut *order, &mut *waiting);
            return Self::turns_aside(tickets, told, waiting, room, (unstaffed, unlisted), now);
        }
        while let Some(&(_, id)) = order.first() {
            let mut turned = false;
            let mut filed = tickets.get_mut(&id);
            if let Some(ticket) = filed.as_deref_mut() {
                let free = unstaffed || unlisted;
                let booked = !free && room.book(ticket.part, ticket.pools, Some(ticket.band));
                if !free && !booked {
                    break;
                }
                let booked = if booked {
                    ticket.mark_aged_if(passes, room, now);
                    TurnBooking::Room(room.number())
                } else {
                    TurnBooking::None
                };
                ticket.turn(now, booked);
                Self::tell(told, ticket, id);
                turned = true;
            }
            // No rings or by-size order here: tested before the loop.
            order.leave_first_unsized(filed.as_deref());
            *waiting = waiting.saturating_sub(1);
            if unlisted && turned {
                break;
            }
        }
        room.waits(!order.is_empty());
    }

    #[cold]
    #[inline(never)]
    fn turns_aside(
        tickets: &mut FxHashMap<u64, Ticket>,
        told: &mut Told,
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
                let booked = !free && room.book(ticket.part, ticket.pools, Some(ticket.band));
                if !free && !booked {
                    break;
                }
                let booked = if booked {
                    ticket.mark_aged_if(true, room, now);
                    TurnBooking::Room(room.number())
                } else {
                    TurnBooking::None
                };
                ticket.turn(now, booked);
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

    #[cold]
    #[inline(never)]
    fn starved<const TURN: bool>(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut Told,
        waiting: (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
    ) -> bool {
        Self::starved_for::<TURN>((tickets, turned), waiting, (room, now), None).done
    }

    #[cold]
    #[inline(never)]
    fn starved_for<const TURN: bool>(
        (tickets, turned): (&mut FxHashMap<u64, Ticket>, &mut Told),
        (order, waiting): (&mut Order, &mut u32),
        (room, now): (&dyn Room, Instant),
        arrival: Option<(i32, bool)>,
    ) -> StarvedPass {
        let entries = room.entries();
        if TURN && entries.walks() {
            Self::fits_ahead(tickets, turned, (order, waiting), room, now);
            return StarvedPass::default();
        }
        let mut went = entries.ages();
        let mut pass = StarvedPass::default();
        while went {
            went = entries.ageing().any(|entry| {
                let (lowest, highest) = entry.bands;
                let sf = entry.queue_order == QueueOrder::SmallestFirst;
                let threshold = Duration::from_millis(entry.starvation_threshold_ms.into());
                let starved = Starved::of((highest, now, threshold));
                let can_age = order.can_age(highest, starved);
                let check_sf = sf
                    && order
                        .by_size()
                        .is_some_and(|bs| bs.interleave_left(highest) > 0);
                let first = match order.first().copied() {
                    Some((Reverse(band), _)) if band > highest => {
                        if !can_age && !check_sf {
                            return false;
                        }
                        let run = (Reverse(highest), u64::MIN)..=(Reverse(lowest), u64::MAX);
                        order.range(run).next().copied()
                    }
                    first => first.filter(|&(Reverse(band), _)| band >= lowest),
                };
                let Some((band, id)) = first else {
                    if let Some(bs) = order.by_size_mut().filter(|_| sf) {
                        bs.set_interleave(highest, 0);
                    }
                    return false;
                };
                let Some(ticket) = tickets.get(&id) else {
                    return false;
                };
                if !starved.at(ticket.issued) {
                    let until = Duration::from_millis(entry.passed_until_ms().into());
                    if sf && now.saturating_duration_since(ticket.ordered) < until {
                        if let Some(bs) = order.by_size_mut() {
                            bs.set_interleave(band.0, 0);
                        }
                    }
                    return false;
                }
                let higher = order.first().is_some_and(|&(Reverse(top), _)| top > band.0)
                    || arrival.is_some_and(|(ab, _)| ab > band.0);
                if higher && !can_age {
                    return false;
                }
                let by_size_head = sf
                    && !put_back(id)
                    && order
                        .by_size()
                        .is_some_and(|bs| bs.holds(band, ticket.part, id));
                if by_size_head {
                    let head = (band, smallest_first::size(ticket.part));
                    let pair = (&mut *order, &mut *waiting);
                    let aged = higher.then_some(starved);
                    if Self::interleave_smallest((tickets, turned), pair, (room, now), head, aged) {
                        if aged.is_some() {
                            order.record_aged(highest, now, threshold);
                        }
                        return true;
                    }
                }
                let Some(ticket) = tickets.get_mut(&id) else {
                    return false;
                };
                let (booked, bypassed) = if higher {
                    (room.book(ticket.part, ticket.pools, None), true)
                } else {
                    let normal = if let Some((_, bypass_deferred)) = arrival {
                        match room.book_fast(ticket.part, ticket.pools, band.0) {
                            FastBook::Booked => true,
                            FastBook::NoRoom => false,
                            FastBook::Dirty | FastBook::Unsummarized
                                if bypass_deferred && can_age =>
                            {
                                false
                            }
                            state @ (FastBook::Dirty | FastBook::Unsummarized) => {
                                turned.defer_ticket(ticket);
                                pass.deferred = true;
                                pass.can_age |= can_age;
                                if state == FastBook::Dirty {
                                    pass.dirty_head = Some((band, id, ticket.part, ticket.pools));
                                }
                                return false;
                            }
                        }
                    } else {
                        room.book(ticket.part, ticket.pools, Some(band.0))
                    };
                    if normal {
                        (true, false)
                    } else {
                        (can_age && room.book(ticket.part, ticket.pools, None), true)
                    }
                };
                if !booked {
                    return false;
                }
                let booking = if bypassed {
                    TurnBooking::Aged
                } else {
                    TurnBooking::Room
                };
                ticket.counts = Counts::Aged;
                ticket.starved = true;
                ticket.turn(now, booking(room.number()));
                Self::tell(turned, ticket, id);
                order.leave(&(band, id), ticket);
                if bypassed {
                    order.record_aged(highest, now, threshold);
                }
                *waiting = waiting.saturating_sub(1);
                if by_size_head {
                    if let Some(bs) = order.by_size_mut() {
                        bs.credit_interleave(band.0);
                    }
                }
                true
            });
        }
        if TURN && entries.every_turn() {
            Self::turns_ahead(tickets, turned, (&mut *order, waiting), room, now, None);
            room.waits(!order.is_empty());
            pass.done = true;
        }
        pass
    }

    #[cold]
    #[inline(never)]
    fn interleave_smallest(
        (tickets, turned): (&mut FxHashMap<u64, Ticket>, &mut Told),
        (order, waiting): (&mut Order, &mut u32),
        (room, now): (&dyn Room, Instant),
        (band, head_size): (Reverse<i32>, u32),
        aged_only: Option<Starved>,
    ) -> bool {
        let Some(bs) = order.by_size().filter(|bs| bs.interleave_left(band.0) > 0) else {
            return false;
        };
        let mut reach = [0_u64; REACH];
        let held = bs.read_smaller(band.0, head_size, &mut reach);
        let mut too_large: Option<(Part, u8)> = None;
        let mut refused: Option<u8> = None;
        for &id in reach.iter().take(held) {
            let Some(ticket) = tickets.get_mut(&id) else {
                continue;
            };
            if aged_only.is_some_and(|starved| !starved.at(ticket.issued)) {
                continue;
            }
            if aged_only.is_none() {
                let stated = Some((ticket.part, ticket.pools));
                if stated == too_large {
                    continue;
                }
                if !room.candidate(ticket.part, ticket.pools, band.0) {
                    too_large = stated;
                    continue;
                }
            } else if refused == Some(ticket.pools) {
                continue;
            }
            let book_band = aged_only.is_none().then_some(band.0);
            if !room.book(ticket.part, ticket.pools, book_band) {
                if aged_only.is_some() {
                    refused = Some(ticket.pools);
                }
                continue;
            }
            let booking = if aged_only.is_some() {
                (ticket.counts, ticket.starved) = (Counts::Aged, true);
                TurnBooking::Aged(room.number())
            } else {
                TurnBooking::Room(room.number())
            };
            ticket.turn(now, booking);
            Self::tell(turned, ticket, id);
            order.leave(&(band, id), ticket);
            *waiting = waiting.saturating_sub(1);
            if let Some(bs) = order.by_size_mut() {
                bs.spend_interleave(band.0);
            }
            return true;
        }
        false
    }

    #[cold]
    #[inline(never)]
    fn finish_exact_head(
        locked: &mut FileLock<'_>,
        asked: &Asked<'_>,
        room: &dyn Room,
        (lent, head_band, head_id, part, pools): (u64, Reverse<i32>, u64, Part, u8),
        names: Option<&(Arc<str>, Arc<str>)>,
        now: Instant,
    ) -> bool {
        let file = &mut **locked;
        let promoted = (lent == file.under && !file.closed)
            .then(|| {
                let held = file.held.get_mut(asked.admission)?;
                let order = held.orders.get_mut(asked.model)?;
                let ticket = (order.first() == Some(&(head_band, head_id)))
                    .then(|| file.tickets.get_mut(&head_id))??;
                if ticket.stands != Stands::Waiting || ticket.part != part || ticket.pools != pools
                {
                    return None;
                }
                ticket.counts = Counts::Aged;
                ticket.starved = true;
                ticket.turn(now, TurnBooking::Room(room.number()));
                Self::tell(&mut file.turned, ticket, head_id);
                order.leave(&(head_band, head_id), ticket);
                held.waiting = held.waiting.saturating_sub(1);
                Some(())
            })
            .flatten()
            .is_some();
        if promoted {
            return true;
        }
        if lent != file.under {
            room.unbook_quiet(part, pools);
        } else if room.needs_unobservable_refresh() {
            room.defer_unbook(part, pools, true);
            if let Some((adm, model)) = names {
                file.turned.defer_refresh(adm, model, pools);
            }
        } else {
            room.unbook(part, pools);
        }
        false
    }

    #[cold]
    #[inline(never)]
    fn maybe_starved_ahead(
        locked: &mut FileLock<'_>,
        asked: &Asked<'_>,
        room: &dyn Room,
        (lent, cap, returned, listable, paid): (u64, u16, bool, bool, bool),
        kept: &mut Option<u64>,
        now: Instant,
    ) -> Result<Option<StarvedAhead>, Admitted> {
        let names = {
            let Some((adm, held)) = locked.held.get_key_value(asked.admission) else {
                return Ok(None);
            };
            let Some((mdl, order)) = held.orders.get_key_value(asked.model) else {
                return Ok(None);
            };
            if order.is_empty() {
                return Ok(None);
            }
            (Arc::clone(adm), Arc::clone(mdl))
        };
        let entries = room.entries();
        let own = entries.of_band(asked.band);
        let band = own.map_or_else(|| entries.queue_of(asked.band), |own| own.bands.1);
        let before = locked
            .held
            .get(asked.admission)
            .map_or(0, |held| held.waiting);
        let read_cap = |file: &File| {
            let Some(held) = file.held.get(asked.admission) else {
                return (None, false, false, Held::of_entry(None, own), false);
            };
            let order = held.orders.get(asked.model);
            let first = order.and_then(Order::first).copied();
            let emptied = order.is_some_and(Order::is_empty);
            let full = held.waiting >= u32::from(cap);
            let of_entry = Held::of_entry(Some(held), own);
            let can_free = if matches!(of_entry, OfEntry::Full) {
                own.zip(first)
                    .is_some_and(|(e, (Reverse(b), _))| e.names(b))
            } else {
                full
            };
            (first, emptied, full, of_entry, can_free)
        };
        let (mut first, mut emptied, mut deferred, mut unlocked, mut promoted) =
            (None, false, false, false, false);
        let (mut full, mut of_entry) = (false, OfEntry::Unnamed);
        for bypass in [false, true] {
            let mut pass = StarvedPass::default();
            let file = &mut **locked;
            if lent == file.under {
                if let Some(held) = file.held.get_mut(asked.admission) {
                    if let Some(order) = held.orders.get_mut(asked.model) {
                        let files = (&mut file.tickets, &mut file.turned);
                        let waiting = (&mut *order, &mut held.waiting);
                        pass = Self::starved_for::<false>(
                            files,
                            waiting,
                            (room, now),
                            Some((band, bypass)),
                        );
                        deferred |= pass.deferred;
                    }
                }
            }
            let can_free;
            (first, emptied, full, of_entry, can_free) = read_cap(locked);
            if bypass || !can_free || !asked.holds || locked.closed || lent != locked.under {
                break;
            }
            if let Some((head_band, head_id, part, pools)) = pass.dirty_head {
                unlocked = true;
                if locked.unlocked(|| room.book_exact(part, pools, head_band.0)) == Some(true) {
                    promoted |= Self::finish_exact_head(
                        locked,
                        asked,
                        room,
                        (lent, head_band, head_id, part, pools),
                        Some(&names),
                        now,
                    );
                }
                if lent != locked.under || of_an_older_term(asked.minted_under, locked.led) {
                    return Err(Admitted::Passed { booked: None });
                }
                let still_can_free;
                (first, emptied, full, of_entry, still_can_free) = read_cap(locked);
                if !still_can_free || locked.closed {
                    break;
                }
            } else if !pass.can_age {
                break;
            }
        }
        let file = &mut **locked;
        if let Some(order) = file
            .held
            .get(asked.admission)
            .filter(|held| held.waiting != before || promoted)
            .and_then(|held| held.orders.get(asked.model))
            .filter(|order| !order.is_empty())
        {
            file.turned.defer_order(order, &file.tickets);
        }
        if emptied {
            file.drop_empty(asked.admission, asked.model, Some(now));
        }
        if unlocked {
            if let Some(early) =
                file.recheck_unlocked(asked, room, (lent, returned, listable), (kept, paid), now)
            {
                return Err(early);
            }
        }
        Ok(Some(StarvedAhead {
            band,
            names,
            of_entry,
            full,
            first,
            deferred,
        }))
    }

    #[cold]
    #[inline(never)]
    fn recheck_unlocked(
        &self,
        asked: &Asked<'_>,
        room: &dyn Room,
        (lent, returned, listable): (u64, bool, bool),
        (kept, paid): (&mut Option<u64>, bool),
        now: Instant,
    ) -> Option<Admitted> {
        if lent < self.under || of_an_older_term(asked.minted_under, self.led) {
            return Some(Admitted::Passed { booked: None });
        }
        if room.unstaffed() {
            return Some(Admitted::Arrived {
                booked: None,
                returned,
                listable,
            });
        }
        if let Some(id) = (!paid).then_some(*kept).flatten() {
            if let Some(t) = self.tickets.get(&id) {
                if t.gateway == asked.gateway
                    && t.stands == Stands::Waiting
                    && *t.model == *asked.model
                    && t.pools == asked.pools
                    && *t.admission == *asked.admission
                {
                    let left = t.waiter.deadline.saturating_duration_since(now);
                    return Some(Admitted::Held {
                        id,
                        max_wait_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
                        filed: false,
                    });
                }
                *kept = None;
            } else if self.charged_here.holds(id) {
                *kept = None;
            }
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn seeks(
        &mut self,
        id: u64,
        (listed, looks): (bool, bool),
        entries: &BandEntries,
        now: Instant,
    ) -> Option<(u64, Seeker)> {
        let ticket = self.tickets.get_mut(&id)?;
        if listed && ticket.counts == Counts::End {
            ticket.listed(true);
        }
        if !looks {
            return None;
        }
        let (admission, model, band, part, pools, stated, issued) = {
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
                ticket.issued,
            )
        };
        let held = self.held.get(&admission)?;
        let order = held.orders.get(&model)?;
        if order.first() != Some(&(Reverse(band), id))
            || Self::order_has_starved(&self.tickets, order, entries, now)
        {
            return None;
        }
        let aged = order.ticket_aged((band, issued), entries, now);
        if let Some(ticket) = self.tickets.get_mut(&id) {
            ticket.seek = Seek::Claimed;
        }
        Some((self.under, (part, pools, (stated, aged))))
    }

    /// Leaves out the order's first ticket: it is the one that seeks, and starved it takes the room.
    fn order_has_starved(
        tickets: &FxHashMap<u64, Ticket>,
        order: &Order,
        entries: &BandEntries,
        now: Instant,
    ) -> bool {
        entries.ageing().any(|entry| {
            let (lowest, highest) = entry.bands;
            let threshold = Duration::from_millis(entry.starvation_threshold_ms.into());
            let starved = Starved::of((highest, now, threshold));
            if !order.can_age(highest, starved) {
                return false;
            }
            let run = (Reverse(highest), u64::MIN)..=(Reverse(lowest), u64::MAX);
            let first = order.range(run).next();
            let first = first.filter(|&key| Some(key) != order.first());
            let first = first.and_then(|(_, id)| tickets.get(id));
            first.is_some_and(|first| starved.at(first.issued))
        })
    }

    fn still_waiting(&self, id: u64) -> bool {
        self.tickets
            .get(&id)
            .is_some_and(|ticket| ticket.stands == Stands::Waiting)
    }

    /// Sets [`Seek::Claimed`] only when it returns `Some`; on every `None` the ticket keeps
    /// [`Seek::Deferred`] for a later wake to collect.
    #[cold]
    #[inline(never)]
    fn claim_deferred_seek(
        &mut self,
        id: u64,
        lent: u64,
        room: &dyn Room,
        now: Instant,
    ) -> Option<Seeker> {
        if lent != self.under {
            return None;
        }
        let now = tokio::time::Instant::now().into_std().max(now);
        let (admission, model, band, part, pools, stated, issued) = {
            let ticket = self.tickets.get(&id)?;
            if ticket.stands != Stands::Waiting
                || ticket.under != self.under
                || ticket.seek != Seek::Deferred
                || now >= ticket.waiter.deadline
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
                ticket.issued,
            )
        };
        if room.unbooking_closed() || !room.sought(stated).1 {
            return None;
        }
        let entries = room.entries();
        let order = self
            .held
            .get(&admission)
            .and_then(|held| held.orders.get(&model))
            .filter(|order| {
                order.first() == Some(&(Reverse(band), id))
                    && !Self::order_has_starved(&self.tickets, order, entries, now)
            })?;
        let aged = order.ticket_aged((band, issued), entries, now);
        if let Some(ticket) = self.tickets.get_mut(&id) {
            ticket.seek = Seek::Claimed;
        }
        Some((part, pools, (stated, aged)))
    }

    /// Does not mutate [`Ticket::seek`], so an unwind during a multi-order pass never consumes
    /// unattempted deferred seeks.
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
            || now >= ticket.waiter.deadline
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

    #[cold]
    #[inline(never)]
    fn arm_promoted(
        tickets: &mut FxHashMap<u64, Ticket>,
        order: &Order,
        prev: Option<Key>,
        under: u64,
    ) {
        let Some(&head) = order.first() else {
            return;
        };
        if Some(head) == prev {
            return;
        }
        if let Some(ticket) = tickets.get_mut(&head.1) {
            if ticket.stands == Stands::Waiting
                && ticket.under == under
                && ticket.seek == Seek::Idle
                && !ticket.waiter.taken.load(Ordering::Acquire)
            {
                ticket.seek = Seek::Deferred;
            }
        }
    }

    fn head_of(&self, admission: &str, model: &str) -> Option<Key> {
        self.held
            .get(admission)
            .and_then(|held| held.orders.get(model))
            .and_then(|order| order.first().copied())
    }

    fn arm_promoted_for(&mut self, admission: &str, model: &str, prev: Option<Key>, lent: u64) {
        if lent != self.under {
            return;
        }
        let Some(order) = self
            .held
            .get(admission)
            .and_then(|held| held.orders.get(model))
        else {
            return;
        };
        Self::arm_promoted(&mut self.tickets, order, prev, self.under);
    }

    #[cold]
    #[inline(never)]
    fn fits_ahead(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut Told,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
    ) {
        if room.entries().ages() {
            Self::starved::<false>(tickets, turned, (&mut *order, &mut *waiting), room, now);
        }
        while let Some(&(_, id)) = order.first() {
            let Some(ticket) = tickets.get_mut(&id) else {
                break;
            };
            if !room.book(ticket.part, ticket.pools, Some(ticket.band)) {
                break;
            }
            ticket.mark_aged_if(true, room, now);
            ticket.turn(now, TurnBooking::Room(room.number()));
            Self::tell(turned, ticket, id);
            order.leave_first(Some(ticket));
            *waiting = waiting.saturating_sub(1);
        }
        if order.len() > 1 {
            Self::chosen(tickets, turned, (order, waiting), room, now);
        }
    }

    /// The caller gives no turn by arrival after this: it would retry a booking that failed here
    /// and could go into a lower band ahead of that band's pass.
    #[cold]
    #[inline(never)]
    fn turns_ahead(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut Told,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
        only: Option<i32>,
    ) {
        let entries = room.entries();
        let mut passed = None;
        let mut held_back = None;
        while let Some(&(Reverse(band), id)) = order.first() {
            if only.is_some_and(|of| of != band) {
                return;
            }
            let (by, until) = entries.order_of(band);
            let every = BandTerms::every_turn(by);
            if every && passed != Some(band) && held_back != Some(id) && !put_back(id) {
                if order.len() > 1 {
                    let waiting = (&mut *order, &mut *waiting);
                    if Self::chosen(tickets, turned, waiting, room, now) {
                        passed = Some(band);
                    } else {
                        held_back = order.first().map(|at| at.1);
                    }
                    // The pass may have given the first ticket its turn.
                    continue;
                }
                if by == QueueOrder::SmallestFirst
                    && order
                        .by_size()
                        .is_some_and(|bs| bs.interleave_left(band) > 0)
                {
                    let asks = (band, now, Duration::from_millis(until.into()));
                    if tickets
                        .get(&id)
                        .is_some_and(|t| !Self::sf_head_aged(t, entries, asks))
                    {
                        if let Some(bs) = order.by_size_mut() {
                            bs.set_interleave(band, 0);
                        }
                    }
                }
                passed = Some(band);
            }
            let Some(ticket) = tickets.get_mut(&id) else {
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
            let credit_sf = by == QueueOrder::SmallestFirst
                && held_back == Some(id)
                && !put_back(id)
                && order
                    .by_size()
                    .is_some_and(|bs| bs.holds(Reverse(band), ticket.part, id));
            ticket.mark_aged_if(entries.ages(), room, now);
            ticket.turn(now, TurnBooking::Room(room.number()));
            Self::tell(turned, ticket, id);
            order.leave_first(Some(ticket));
            *waiting = waiting.saturating_sub(1);
            if credit_sf {
                if let Some(bs) = order.by_size_mut() {
                    bs.credit_interleave(band);
                }
            }
        }
        if order.len() > 1
            && only.is_none_or(|of| order.first().is_some_and(|at| at.0 == Reverse(of)))
        {
            Self::chosen(tickets, turned, (order, waiting), room, now);
        }
    }

    #[cold]
    #[inline(never)]
    fn chosen(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut Told,
        waiting: (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
    ) -> bool {
        let Some(&(Reverse(band), id)) = waiting.0.first() else {
            return false;
        };
        if put_back(id) {
            return false;
        }
        let (by, until) = room.entries().order_of(band);
        let asks = (band, now, Duration::from_millis(until.into()));
        match by {
            QueueOrder::FirstFit => Self::pass::<FirstFit>(tickets, turned, waiting, room, asks),
            QueueOrder::BestFit => Self::pass::<BestFit>(tickets, turned, waiting, room, asks),
            QueueOrder::Fifo => false,
            QueueOrder::SmallestFirst => Self::pass_by_size(tickets, turned, waiting, room, asks),
            QueueOrder::TenantFair => {
                Self::pass::<TenantFair>(tickets, turned, waiting, room, asks)
            }
        }
    }

    fn sf_head_aged(ticket: &Ticket, entries: &BandEntries, (_, now, until): Asks) -> bool {
        now.saturating_duration_since(ticket.ordered) >= until || ticket.aged(entries, now)
    }

    #[inline(never)]
    fn pass_by_size(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut Told,
        waiting: (&mut Order, &mut u32),
        room: &dyn Room,
        asks: Asks,
    ) -> bool {
        let (band, now, _) = asks;
        let head = waiting.0.first().copied().and_then(|(hb, id)| {
            let t = tickets.get(&id)?;
            let aged = hb == Reverse(band) && Self::sf_head_aged(t, room.entries(), asks);
            aged.then_some((hb, id, t.part))
        });
        if let Some((hb, id, part)) = head {
            let sized = waiting.0.by_size().is_some_and(|bs| bs.holds(hb, part, id));
            let key = (hb, smallest_first::size(part));
            while sized
                && Self::interleave_smallest(
                    (tickets, turned),
                    (&mut *waiting.0, &mut *waiting.1),
                    (room, now),
                    key,
                    None,
                )
            {}
            return false;
        }
        if let Some(bs) = waiting.0.by_size_mut() {
            bs.set_interleave(band, 0);
        }
        Self::pass::<SmallestFirst>(tickets, turned, waiting, room, asks)
    }

    #[inline(always)]
    fn pass<C: Chooses>(
        tickets: &mut FxHashMap<u64, Ticket>,
        turned: &mut Told,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        asks: Asks,
    ) -> bool {
        let (band, now, until) = asks;
        let first_waited = |order: &Order, tickets: &FxHashMap<u64, Ticket>| {
            let first = order.first().filter(|at| at.0 == Reverse(band));
            let first = first.and_then(|at| tickets.get(&at.1));
            first.is_some_and(|t| now.saturating_duration_since(t.ordered) >= until)
        };
        if (C::EVERY_TURN && first_waited(order, tickets))
            || C::held_back(order, tickets, band, None)
        {
            return false;
        }
        let ages = room.entries().ages();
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
                ticket.mark_aged_if(ages && order.first() == Some(&at), room, now);
                ticket.turn(now, TurnBooking::Room(room.number()));
                Self::tell(turned, ticket, at.1);
                order.leave(&at, ticket);
                *waiting = waiting.saturating_sub(1);
            }
            by.went(order, at, booked);
            if booked && C::held_back(order, tickets, band, Some(&at)) {
                return false;
            }
        }
        !(C::EVERY_TURN && first_waited(order, tickets))
    }

    #[cold]
    #[inline(never)]
    fn lines_up(
        &mut self,
        (id, band): (u64, i32),
        asked: &Asked<'_>,
        room: &dyn Room,
        (lent, pass): (u64, bool),
        now: Instant,
    ) {
        let by = room.entries().order_of(band).0;
        if by == QueueOrder::TenantFair {
            let held = self.held.get_mut(asked.admission);
            if let Some(order) = held.and_then(|held| held.orders.get_mut(asked.model)) {
                let key = (Reverse(band), id);
                let ahead = order.lined_ahead(&key).and_then(|id| self.tickets.get(&id));
                if let Some(later) = ahead.map(|t| t.ordered).filter(|&at| at > now) {
                    if let Some(ticket) = self.tickets.get_mut(&id) {
                        ticket.ordered = later;
                    }
                }
                order.join_line(&key, asked.tenant, &mut self.spare_held.rings);
            }
        } else if by == QueueOrder::SmallestFirst {
            self.files_by_size((id, band), asked, now);
        }
        if pass {
            self.fits_behind(asked, band, room, lent, now);
        }
    }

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
        if order.first().is_none_or(|at| at.0 != Reverse(band)) {
            return;
        }
        // Only this pass moves `held.waiting` under the file lock; stay inside `band`.
        let before = held.waiting;
        let waiting = (&mut *order, &mut held.waiting);
        if !Self::chosen(&mut self.tickets, &mut self.turned, waiting, room, now)
            && held.waiting != before
        {
            let waiting = (&mut *order, &mut held.waiting);
            Self::turns_ahead(
                &mut self.tickets,
                &mut self.turned,
                waiting,
                room,
                now,
                Some(band),
            );
        }
        if held.waiting != before && order.first().is_some_and(|at| at.0 != Reverse(band)) {
            self.turned.defer_order(order, &self.tickets);
        }
        let emptied = order.is_empty();
        room.waits(!emptied);
        if emptied {
            self.drop_empty(asked.admission, asked.model, Some(now));
        }
    }

    /// Two requests read their clocks before taking the lock, so a later number may carry an
    /// earlier instant; the new ticket's ordering instant is raised to the one just ahead of it.
    #[inline(never)]
    fn files_by_size(&mut self, (id, band): (u64, i32), asked: &Asked<'_>, now: Instant) {
        let held = self.held.get_mut(asked.admission);
        let Some(order) = held.and_then(|held| held.orders.get_mut(asked.model)) else {
            return;
        };
        let key = (Reverse(band), id);
        if !order.any_behind(&key) {
            order.sized(key, asked.part, &mut self.spare_held.by_size);
        }
        let ahead = order.ahead_of(&key).and_then(|at| self.tickets.get(&at.1));
        if let Some(later) = ahead.map(|ticket| ticket.ordered).filter(|&at| at > now) {
            if let Some(ticket) = self.tickets.get_mut(&id) {
                ticket.ordered = later;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn sized_again(&mut self, rooms: &impl Rooms) {
        if rooms.number() != self.under {
            return;
        }
        self.each_order((rooms, None), |tickets, _, (order, _), room| {
            let entries = room.as_ref().map(Room::entries);
            order.prune_aged(entries);
            let says = entries.is_some_and(BandEntries::by_size);
            if !says && !order.keeps_by_size() {
                return;
            }
            let by_size = |band| {
                entries.is_some_and(|entries| entries.order_of(band).0 == QueueOrder::SmallestFirst)
            };
            let record = |id| tickets.get(&id).map(|ticket| (ticket.part, ticket.ordered));
            order.sized_again(by_size, record);
        });
    }

    #[inline(always)]
    fn tell(turned: &mut Told, ticket: &Ticket, id: u64) {
        if ticket.booked_room().is_some() {
            turned.booked_turns += 1;
        }
        if Arc::strong_count(&ticket.waiter) > 1 {
            turned
                .wakes
                .push(WakeOne::Waiter(Arc::clone(&ticket.waiter)));
        }
        if ticket.gateway != GatewayId::LOCAL {
            if let Some(place) = ticket.place(id) {
                let list = turned.gateways.entry(ticket.gateway).or_default();
                list.list(place);
                turned.wakes.push(WakeOne::Turned(list.wake()));
            }
        }
    }

    #[cfg(feature = "controller")]
    #[cold]
    #[inline(never)]
    fn name_out(&mut self, gateway: GatewayId, lease: u64) -> bool {
        let Some(turned) = self.turned.get(&gateway).filter(|t| t.name(lease)) else {
            return false;
        };
        self.turned.wakes.push(WakeOne::Turned(turned.wake()));
        true
    }

    fn leave(&mut self, id: u64) -> Option<(Ticket, bool)> {
        self.leave_inner(id, true)
    }

    fn leave_inner(&mut self, id: u64, clear_if_idle: bool) -> Option<(Ticket, bool)> {
        let ticket = self.tickets.remove(&id)?;
        let mut emptied = false;
        if ticket.stands == Stands::Waiting {
            emptied = self.unfile((&ticket.admission, &ticket.model), (id, &ticket));
        } else {
            if ticket.booked_room().is_some() {
                self.turned.booked_turns = self.turned.booked_turns.saturating_sub(1);
                if clear_if_idle {
                    self.clear_retained_if_idle();
                }
            }
            if let Some(place) = ticket.place(id) {
                if let Some(turned) = self.turned.get(&ticket.gateway) {
                    turned.left(place);
                }
            }
        }
        Some((ticket, emptied))
    }

    fn order_has_waiting(&self, admission: &str, model: &str) -> bool {
        let ok = |h: &Held| h.orders.get(model).is_some_and(|o| !o.is_empty());
        !self.tickets.is_empty() && self.held.get(admission).is_some_and(ok)
    }

    /// A booking on an older spec's room is not released: those load limits are gone.
    /// May release `Tickets::file`; callers must revalidate state read before the call.
    fn release_ticket<'a, R: Rooms>(
        (tickets, file): (&Tickets, &mut FileLock<'_>),
        (ticket, mut emptied): (&Ticket, bool),
        (end, until): (TicketEnd, Instant),
        (rooms, defer): (&'a R, bool),
    ) -> Option<R::Room<'a>> {
        if ticket.stands == Stands::Closed
            && (!emptied || matches!(ticket.waiter.read(), Some(Wait::Expired { .. })))
        {
            return None;
        }
        let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
        // A turn survives a push even if its admission does not.
        if let Some(on) = ticket.booked_room() {
            if room.as_ref().is_none_or(|room| room.number() != on) {
                file.first.finish(on, matches!(end, TicketEnd::Turn));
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
        let under = rooms.number();
        let unbook = ticket.booked_room() == Some(room.number());
        if defer && rooms.needs_unobservable_refresh(&room) {
            (unbook || emptied).then(|| room.defer_unbook(ticket.part, ticket.pools, unbook));
            file.turned
                .defer_refresh(&ticket.admission, &ticket.model, ticket.pools);
            (emptied && under == file.under).then(|| room.waits(false));
            return None;
        }
        if defer && room.entries().sizes_tickets() {
            unbook.then(|| room.unbook_quiet(ticket.part, ticket.pools));
            (!emptied && under == file.under).then(|| file.turned.defer_ticket(ticket));
            (emptied && under == file.under).then(|| room.waits(false));
            return None;
        }
        let clear = (emptied && under == file.under).then_some((tickets, ticket, under));
        let part = (ticket.part, ticket.pools);
        if release_left((file, rooms), &room, part, (unbook, clear)) {
            if under != file.under {
                return None;
            }
            emptied = !file.order_has_waiting(&ticket.admission, &ticket.model);
        }
        if emptied {
            if under == file.under {
                room.waits(false);
            }
            return None;
        }
        (under == file.under).then_some(room)
    }

    /// May release `Tickets::file`; callers must revalidate state read before the call.
    fn left<'a, R: Rooms>(
        (tickets, file): (&Tickets, &mut FileLock<'_>),
        (ticket, emptied): (&Ticket, bool),
        ended: (TicketEnd, Instant),
        rooms: &'a R,
        now: Instant,
    ) -> Option<DeferredSeek<R::Room<'a>>> {
        Self::left_in(
            (tickets, file),
            (ticket, emptied),
            ended,
            (rooms, now, false),
        )
    }

    fn left_in<'a, R: Rooms>(
        (tickets, file): (&Tickets, &mut FileLock<'_>),
        (ticket, emptied): (&Ticket, bool),
        ended: (TicketEnd, Instant),
        (rooms, now, defer): (&'a R, Instant, bool),
    ) -> Option<DeferredSeek<R::Room<'a>>> {
        let room = Self::release_ticket((tickets, file), (ticket, emptied), ended, (rooms, defer))?;
        let passes = room.entries().passes();
        file.wake(
            &ticket.admission,
            &ticket.model,
            &room,
            passes,
            rooms.number(),
            now,
        );
        file.deferred_for(&ticket.admission, &ticket.model, &room, rooms.number(), now)
            .map(|id| DeferredSeek(id, rooms.number(), room))
    }

    #[cfg(any(test, feature = "controller"))]
    fn held_by(&self, gateway: GatewayId) -> Vec<u64> {
        let theirs = |(&id, ticket): (&u64, &Ticket)| (ticket.gateway == gateway).then_some(id);
        self.tickets.iter().filter_map(theirs).collect()
    }

    #[cfg(any(test, feature = "controller"))]
    fn leave_as_given_up<'a, R: Rooms>(
        (tickets, locked): (&Tickets, &mut FileLock<'_>),
        (gone, drop_turned): (Vec<u64>, Option<GatewayId>),
        rooms: &'a R,
        now: Instant,
    ) -> Vec<DeferredSeek<R::Room<'a>>> {
        let gone: Vec<_> = gone.into_iter().filter_map(|id| locked.leave(id)).collect();
        drop_turned.and_then(|g| locked.turned.remove(&g));
        let gone = gone.into_iter().map(|(t, _)| ((TicketEnd::Client, now), t));
        let mut deferred = drain_left((tickets, locked), gone, (rooms, now));
        deferred.retain(|DeferredSeek(id, _, _)| locked.still_waiting(*id));
        deferred
    }

    #[cfg(any(test, feature = "controller"))]
    fn leave_all<R: Rooms>(own: (&Tickets, &mut FileLock<'_>), rooms: &R, now: Instant) {
        let (tickets, file) = own;
        for ticket in file.tickets.values_mut() {
            ticket.counts = Counts::Nothing;
            if ticket.stands == Stands::Waiting {
                ticket.stands = Stands::Closed;
            }
        }
        file.held.clear();
        file.retained_aged.0.clear();
        file.shrink_empty_held();
        file.spare_held.clear();
        file.turned.booked_turns = 0;
        file.turned.drain().for_each(|(_, turned)| turned.clear());
        let _ = file.turned.take_deferred();
        let taken = std::mem::take(&mut file.tickets).into_values();
        let gone = taken.map(|t| ((TicketEnd::Client, now), t));
        drain_left((tickets, file), gone, (rooms, now));
    }

    fn each_order<'a, R: Rooms>(
        &mut self,
        (rooms, only): (&'a R, Option<&OwedOrders>),
        mut each: impl FnMut(
            &mut FxHashMap<u64, Ticket>,
            &mut Told,
            (&mut Order, &mut u32),
            Option<R::Room<'a>>,
        ),
    ) {
        if let Some(only) = only {
            for (adm, model) in only {
                let Some(held) = self.held.get_mut(adm) else {
                    continue;
                };
                let Some(order) = held.orders.get_mut(model) else {
                    continue;
                };
                let Some(first) = order.first().and_then(|(_, id)| self.tickets.get(id)) else {
                    continue;
                };
                let room = rooms.room(adm, model, first.pools);
                let waiting = (order, &mut held.waiting);
                each(&mut self.tickets, &mut self.turned, waiting, room);
            }
            return;
        }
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

    fn prune_empty_held(&mut self, now: Instant) {
        let (spare, retained, booked) = (
            &mut self.spare_held,
            &mut self.retained_aged,
            self.turned.booked_turns,
        );
        self.held.retain(|admission, held| {
            held.orders.retain(|model, order| {
                if order.is_empty() {
                    SpareHeld::keep_name_ref(&mut spare.model, model);
                    if let Some(pace) = spare.keep_empty_order(order).filter(|_| booked > 0) {
                        retained.keep(admission, Arc::clone(model), pace, Some(now));
                    }
                    return false;
                }
                true
            });
            if held.orders.is_empty() {
                debug_assert_eq!(held.waiting, 0);
                SpareHeld::keep_name_ref(&mut spare.admission, admission);
                spare.keep_orders(std::mem::take(&mut held.orders), held.oversized);
                return false;
            }
            true
        });
    }

    #[cold]
    #[inline(never)]
    fn expire_local_waiting(
        tickets: &mut FxHashMap<u64, Ticket>,
        told: &mut Told,
        (order, waiting): (&mut Order, &mut u32),
        room: &dyn Room,
        now: Instant,
    ) {
        let mut expired = Vec::new();
        for &(_, id) in order.range(..) {
            if let Some(ticket) = tickets.get(&id) {
                if ticket.gateway == GatewayId::LOCAL
                    && ticket.stands == Stands::Waiting
                    && now >= ticket.waiter.deadline
                {
                    expired.push(id);
                }
            }
        }
        if expired.is_empty() {
            return;
        }
        let terms = room.terms();
        for id in expired {
            let Some(ticket) = tickets.get_mut(&id) else {
                continue;
            };
            order.leave(&(Reverse(ticket.band), id), ticket);
            *waiting = waiting.saturating_sub(1);
            ticket.ended(room, TicketEnd::Waited, ticket.waiter.deadline);
            ticket.counts = Counts::Nothing;
            ticket.stands = Stands::Closed;
            let hint = u32::from(terms.hint(ticket.waiter.seed));
            ticket.waiter.mark(EXPIRED | hint << 8);
            if Arc::strong_count(&ticket.waiter) > 1 {
                told.wakes.push(WakeOne::Waiter(Arc::clone(&ticket.waiter)));
            }
        }
        if order.is_empty() {
            room.waits(false);
        }
    }

    fn wake_all<'a, R: Rooms>(
        locked: &mut FileLock<'_>,
        rooms: &'a R,
        now: Instant,
        wake: WakeOrders,
    ) -> Vec<DeferredSeek<R::Room<'a>>> {
        let mut deferred = Vec::new();
        if rooms.number() != locked.under {
            return deferred;
        }
        let refresh = wake != WakeOrders::Woken;
        let stale = if wake.off_path() {
            locked.turned.take_stale()
        } else {
            Some(StaleRooms::default())
        };
        let stale_all = stale.is_none();
        let (only, expire) = if wake == WakeOrders::Deferred {
            let only = locked.turned.take_deferred();
            if only.as_ref().is_some_and(FxHashSet::is_empty)
                && stale.as_ref().is_some_and(FxHashSet::is_empty)
            {
                return deferred;
            }
            (only, Some(None))
        } else if wake.off_path() {
            let taken = locked.turned.take_deferred();
            let expire = match taken {
                None => Some(None),
                Some(set) if !set.is_empty() => Some(Some(set)),
                Some(_) => None,
            };
            (None, expire)
        } else {
            // A report can run inline. Leave pending scans for the notified upkeep task.
            (None, None)
        };
        let should_expire = |adm: &str, model: &str| match &expire {
            None => false,
            Some(None) => true,
            Some(Some(set)) => set.iter().any(|(a, m)| &**a == adm && &**m == model),
        };
        let under = locked.under;
        let mut emptied = false;
        let mut to_refresh = Vec::new();
        let scan = (rooms, only.as_ref());
        locked.each_order(scan, |tickets, told, (order, waiting), room| {
            if let Some(room) = room {
                if refresh && rooms.needs_unobservable_refresh(&room) {
                    if let Some(t) = order.first().and_then(|(_, id)| tickets.get(id)) {
                        to_refresh.push((Arc::clone(&t.admission), Arc::clone(&t.model), room));
                    }
                    return;
                }
                if expire.is_some()
                    && order
                        .first()
                        .and_then(|(_, id)| tickets.get(id))
                        .is_some_and(|t| should_expire(&t.admission, &t.model))
                {
                    Self::expire_local_waiting(tickets, told, (order, waiting), &room, now);
                }
                Self::hand_owed_of(&room, |handed, passes| {
                    let prev = order.first().copied();
                    Self::wake_order(tickets, told, (order, waiting), handed, passes, now);
                    if !handed.left.get() {
                        Self::arm_promoted(tickets, order, prev, under);
                    }
                });
                let passes = room.entries().passes();
                Self::wake_order(tickets, told, (order, waiting), &room, passes, now);
                if !stale_all {
                    if let Some(id) = Self::deferred_from_order(tickets, order, &room, under, now) {
                        deferred.push(DeferredSeek(id, under, room));
                    }
                }
                emptied |= order.is_empty();
            }
        });
        if emptied {
            locked.prune_empty_held(now);
        }
        for (adm, model, pools) in stale.into_iter().flatten() {
            if let Some(room) = rooms.room(&adm, &model, pools) {
                if rooms.needs_unobservable_refresh(&room)
                    && !to_refresh
                        .iter()
                        .any(|(_, _, r)| r.number() == room.number())
                {
                    to_refresh.push((adm, model, room));
                }
            }
        }
        if !to_refresh.is_empty() || stale_all {
            let mut scheduled = FxHashSet::default();
            let mut extra_seen = FxHashSet::default();
            locked.unlocked(|| {
                for (_, _, r) in &to_refresh {
                    if scheduled.insert(r.number()) {
                        rooms.refresh_unobservable(r);
                    }
                }
                if stale_all {
                    extra_seen.clone_from(&scheduled);
                    rooms.refresh_stale_unobservable(&mut extra_seen);
                    for num in &scheduled {
                        extra_seen.remove(num);
                    }
                }
            });
            if rooms.number() != locked.under {
                return Vec::new();
            }
            if stale_all {
                locked.each_order((rooms, None), |tickets, _, (order, _), room| {
                    let Some(room) = room else { return };
                    if extra_seen.remove(&room.number()) {
                        if let Some(t) = order.first().and_then(|(_, id)| tickets.get(id)) {
                            to_refresh.push((Arc::clone(&t.admission), Arc::clone(&t.model), room));
                        }
                    } else if !scheduled.contains(&room.number()) {
                        if let Some(id) =
                            Self::deferred_from_order(tickets, order, &room, under, now)
                        {
                            deferred.push(DeferredSeek(id, under, room));
                        }
                    }
                });
            }
            for (adm, model, room) in to_refresh {
                if should_expire(&adm, &model) {
                    let file = &mut **locked;
                    let mut emptied = false;
                    if let Some(held) = file.held.get_mut(&adm) {
                        if let Some(order) = held.orders.get_mut(&model) {
                            Self::expire_local_waiting(
                                &mut file.tickets,
                                &mut file.turned,
                                (order, &mut held.waiting),
                                &room,
                                now,
                            );
                            emptied = order.is_empty();
                        }
                    }
                    if emptied {
                        file.drop_empty(&adm, &model, Some(now));
                    }
                }
                let owed = |h: &Handed<'_>, a| {
                    let prev = locked.head_of(&adm, &model);
                    locked.wake(&adm, &model, h, a, under, now);
                    if !h.left.get() {
                        locked.arm_promoted_for(&adm, &model, prev, under);
                    }
                };
                Self::hand_owed_of(&room, owed);
                locked.wake(&adm, &model, &room, room.entries().passes(), under, now);
                let id = locked.deferred_for(&adm, &model, &room, under, now);
                deferred.extend(id.map(|id| DeferredSeek(id, under, room)));
            }
        }
        deferred
    }

    #[cold]
    #[inline(never)]
    fn waits_again<R: Rooms>(
        locked: &mut FileLock<'_>,
        (id, mut ticket): (u64, Ticket),
        asked: &Asked<'_>,
        room: &dyn Room,
        rooms: &R,
        now: Instant,
    ) -> Option<(u64, u64)> {
        let (admission, model) = (Arc::clone(&ticket.admission), Arc::clone(&ticket.model));
        let (part, pools, band) = (ticket.part, ticket.pools, ticket.band);
        (ticket.stands, ticket.seek) = (Stands::Waiting, Seek::Idle);
        if ticket.counts == Counts::Aged {
            (ticket.counts, ticket.starved) = (Counts::End, false);
        }
        let file = &mut **locked;
        let fresh = Waiter {
            end: AtomicU32::new(0),
            wake: Notify::new(),
            deadline: ticket.waiter.deadline,
            seed: ticket.waiter.seed,
            terms: ticket.waiter.terms,
            taken: AtomicBool::new(true),
        };
        if let Some(slot) = Arc::get_mut(&mut ticket.waiter) {
            *slot = fresh;
        } else {
            ticket.waiter = file.spare_waiters.take(fresh);
        }
        let held = file
            .held
            .entry(Arc::clone(&admission))
            .or_insert_with(|| Held {
                waiting: 0,
                oversized: false,
                orders: file.spare_held.orders.take().unwrap_or_default(),
            });
        held.waiting += 1;
        let mut new_order = false;
        let order = held.orders.entry(Arc::clone(&model)).or_insert_with(|| {
            new_order = true;
            Order::from_arrivals(file.spare_held.arrivals.take().unwrap_or_default())
        });
        if new_order {
            if let Some(pace) = file.retained_aged.take(&admission, &model, now) {
                order.restore_aged(pace);
            }
        }
        let key = (Reverse(band), id);
        order.join(
            key,
            &Asked {
                band: ticket.stated,
                ..*asked
            },
        );
        let by = room.entries().order_of(band).0;
        order.rejoin(
            key,
            &ticket,
            (asked.tenant, by),
            &file.tickets,
            &mut file.spare_held,
        );
        held.oversized |= new_order && held.orders.capacity() > SPARE_ORDERS_CAP;
        file.tickets.insert(id, ticket);
        room.waits(true);
        let under = rooms.number();
        if room.needs_unobservable_refresh() {
            room.defer_unbook(part, pools, true);
            locked.turned.defer_refresh(&admission, &model, pools);
            return None;
        }
        room.unbook_quiet(part, pools);
        if room.entries().sizes_tickets() {
            locked.turned.defer_key(&admission, &model);
            return None;
        }
        locked.wake(
            &admission,
            &model,
            room,
            room.entries().passes(),
            under,
            now,
        );
        locked
            .deferred_for(&admission, &model, room, under, now)
            .map(|seek_id| (seek_id, under))
    }

    fn hand_owed_of(room: &impl Room, mut wake: impl FnMut(&Handed<'_>, bool)) {
        while let Some(owing) = room.owing() {
            let handed = Handed {
                room: owing,
                left: Cell::new(true),
            };
            wake(&handed, owing.hold().entries.passes());
            if handed.left.get() {
                if let Some(list) = owing.put_out_list() {
                    list.owe();
                }
                break;
            }
        }
    }
}

#[cfg(feature = "controller")]
#[derive(Debug, Default)]
pub(super) struct Tries {
    sent: AtomicU64,
    put_out: AtomicU64,
    lost: AtomicU64,
    untold: AtomicU64,
    said: Mutex<([u64; 4], Option<Instant>)>,
}

#[cfg(feature = "controller")]
const TRIES_SAID_EVERY: Duration = Duration::from_secs(60);

#[cfg(feature = "controller")]
impl Tries {
    fn sent(&self, frames: u64) {
        self.sent.fetch_add(frames, Ordering::Relaxed);
    }

    pub(super) fn put_out(&self) {
        self.put_out.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn lost(&self) {
        self.lost.fetch_add(1, Ordering::Relaxed);
    }

    fn untold(&self) {
        self.untold.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn read(&self) -> [u64; 4] {
        let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
        [&self.sent, &self.put_out, &self.lost, &self.untold].map(read)
    }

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

#[derive(Debug, Default)]
pub(crate) struct Tickets {
    file: FileMutex,
    #[cfg(feature = "follower")]
    asked: asked::AskedTickets,
    #[cfg(feature = "controller")]
    pub(super) tries: Tries,
}

#[derive(Debug)]
pub(crate) struct Pushing<'a>(FileLock<'a>);

impl Pushing<'_> {
    pub(crate) fn tells(&self, rooms: &impl Rooms) {
        for ticket in self.0.tickets.values() {
            if ticket.stands != Stands::Waiting {
                continue;
            }
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            if let Some(room) = room.filter(|room| room.holds(ticket.stated)) {
                room.waits(true);
            }
        }
    }

    pub(crate) fn applied(mut self, rooms: &impl Rooms, now: Instant) -> Wakes {
        Tickets::with_load_defer(rooms, || {
            Tickets::applied(&mut self.0, rooms, now);
            self.0.into_wakes()
        })
    }
}

impl Tickets {
    pub(super) fn first_pass(&self) -> FirstPass {
        self.file.lock().first.clone()
    }

    pub(super) fn any_waits(&self) -> bool {
        self.file.1.load(Ordering::Relaxed)
    }

    pub(crate) fn orders_wake(&self) -> Arc<Notify> {
        Arc::clone(&self.file.lock().turned.orders)
    }

    pub(crate) fn under(rooms: &impl Rooms) -> Self {
        let file = File {
            under: rooms.number(),
            base: membership::base() & (COUNT >> 1),
            ..File::default()
        };
        Self {
            file: FileMutex(Mutex::new(file), AtomicBool::default()),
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
    /// - Under entries that age, at most one starved ticket per queue per `starvation_threshold_ms`
    ///   goes before a new arrival of any band ([`File::maybe_starved_ahead`], which may unlock).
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
        self.admit_with_aged(asked, room, rooms, now, None).0
    }

    /// [`Self::admit`], also returning the removed ticket's booked-turn `(model, aged)` (if any),
    /// ID, and `Paid` record (`Counts::Nothing`) to restore into [`ChargedHere`] on unwind.
    /// `charge` is that of a request which this ask did not charge, for a ticket filed here.
    #[inline(never)]
    pub(crate) fn admit_with_aged(
        &self,
        asked: &Asked<'_>,
        room: &dyn Room,
        rooms: &impl Rooms,
        now: Instant,
        charge: Option<TurnCharge>,
    ) -> (Admitted, Option<TakenTicket>) {
        Self::with_load_defer(rooms, || {
            self.admit_with_aged_inner(asked, room, rooms, now, charge)
        })
    }

    #[inline(always)]
    fn with_load_defer<R>(rooms: &impl Rooms, f: impl FnOnce() -> R) -> R {
        if rooms.reads_in_flight() {
            return Self::with_load_defer_cold(f);
        }
        f()
    }

    #[cold]
    #[inline(never)]
    fn with_load_defer_cold<R>(f: impl FnOnce() -> R) -> R {
        let mut payloads = DeferredPayloads::default();
        let _load_defer = LoadDefer::enter(&mut payloads);
        f()
    }

    #[inline(never)]
    fn admit_with_aged_inner(
        &self,
        asked: &Asked<'_>,
        room: &dyn Room,
        rooms: &impl Rooms,
        now: Instant,
        charge: Option<TurnCharge>,
    ) -> (Admitted, Option<TakenTicket>) {
        #[cfg(test)]
        tests::run_at_the_file();
        let mut locked = self.file.lock();
        let file = &mut *locked;
        if rooms.number() < file.under || of_an_older_term(asked.minted_under, file.led) {
            return (Admitted::Passed { booked: None }, None);
        }
        let mut paid = asked
            .ticket
            .and_then(|id| file.charged_here.take(id, asked, rooms, now));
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
        let mut kept = asked
            .ticket
            .filter(|id| paid.is_some() || (older(id) && free(id)));
        let owed = paid.as_ref().is_some_and(Paid::owed);
        let returned = paid.as_ref().is_some_and(Paid::returned);
        let listable = asked
            .ticket
            .is_none_or(|id| !put_back(id) && paid.as_ref().is_some_and(|p| !p.starved()));
        let mut deferred_left = None;
        match stated {
            Some((id, true, true, deadline, Stands::Waiting)) => {
                let left = deadline.saturating_duration_since(now);
                return (
                    Admitted::Held {
                        id,
                        max_wait_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
                        filed: false,
                    },
                    None,
                );
            }
            // Its own at its turn, or a ticket that is not its own.
            Some((id, plan, named, ..)) => {
                if let Some((ticket, emptied)) = file.leave_inner(id, false) {
                    // A granted ticket is the request's if model and pools match. The
                    // request had its turn: no admission holds it again, whichever one the
                    // spec now names.
                    let turned_at = match ticket.stands {
                        Stands::Turned(at, _) if plan => Some(at),
                        _ => None,
                    };
                    // The turn's booking goes to the request only if it is on the request's own
                    // room.
                    let on = room.number();
                    let booked = match ticket.stands {
                        Stands::Turned(_, TurnBooking::Room(of)) if of == on => Some(false),
                        Stands::Turned(_, TurnBooking::Aged(of)) if of == on => Some(true),
                        _ => None,
                    };
                    if let (Some(at), Some(aged)) = (turned_at, booked) {
                        let check_band = (!aged).then_some(ticket.band);
                        if named
                            && !file.closed
                            && asked.holds
                            && !room.unstaffed()
                            && !room.turn_stands(ticket.part, ticket.pools, check_band)
                        {
                            let left = ticket.waiter.deadline.saturating_duration_since(now);
                            let max_wait_micros =
                                u32::try_from(left.as_micros()).unwrap_or(u32::MAX);
                            if max_wait_micros != 0 {
                                let terms = room.terms();
                                let entries = room.entries();
                                let by_size = !aged && entries.sizes(ticket.band);
                                let (full, band_alone) = if put_back(id) || by_size {
                                    (false, false)
                                } else {
                                    let held = locked.held.get(&*ticket.admission);
                                    let adm = held
                                        .is_some_and(|h| h.waiting >= u32::from(terms.queue_size));
                                    let band = !entries.plain()
                                        && matches!(
                                            Held::of_entry(held, entries.of_band(ticket.band)),
                                            OfEntry::Full
                                        );
                                    (adm || band, !adm && band)
                                };
                                if full {
                                    locked.clear_retained_if_idle();
                                    let deferred = File::left_in(
                                        (self, &mut locked),
                                        (&ticket, emptied),
                                        (TicketEnd::Client, now),
                                        (rooms, now, true),
                                    );
                                    locked.spare_waiters.keep(ticket.waiter);
                                    drop(locked);
                                    self.seek_deferred(deferred, now);
                                    return (
                                        Admitted::Full {
                                            retry_after_secs: terms.hint(asked.seed),
                                            band_alone,
                                            returned: true,
                                        },
                                        None,
                                    );
                                }
                                let deferred = File::waits_again(
                                    &mut locked,
                                    (id, ticket),
                                    asked,
                                    room,
                                    rooms,
                                    now,
                                );
                                drop(locked);
                                if let Some((seek_id, lent)) = deferred {
                                    self.seek_deferred_on(seek_id, lent, room, now);
                                }
                                return (
                                    Admitted::Held {
                                        id,
                                        max_wait_micros,
                                        filed: false,
                                    },
                                    None,
                                );
                            }
                        }
                        file.clear_retained_if_idle();
                        ticket.taken_up(room, now, asked.seed);
                        let booked = Some((ticket.part, ticket.pools));
                        let model = Arc::clone(&ticket.model);
                        let paid = Paid::from_turned(ticket, at, &mut file.spare_waiters);
                        let extra = Some((Some((model, aged)), id, paid));
                        return (Admitted::Passed { booked }, extra);
                    }
                    file.clear_retained_if_idle();
                    let end = if turned_at.is_some() {
                        TicketEnd::Turn
                    } else {
                        TicketEnd::Client
                    };
                    let ended = (end, now);
                    let d = (self, &mut locked);
                    let deferred = File::left_in(d, (&ticket, emptied), ended, (rooms, now, true));
                    if let Some(at) = turned_at {
                        let paid = Paid::from_turned(ticket, at, &mut locked.spare_waiters);
                        drop(locked);
                        self.seek_deferred(deferred, now);
                        return (Admitted::Passed { booked: None }, Some((None, id, paid)));
                    }
                    locked.spare_waiters.keep(ticket.waiter);
                    let moved = rooms.number() < locked.under;
                    if moved || of_an_older_term(asked.minted_under, locked.led) {
                        drop(locked);
                        self.seek_deferred(deferred, now);
                        return (Admitted::Passed { booked: None }, None);
                    }
                    deferred_left = deferred;
                }
            }
            None => {}
        }
        let answer = 'admit: {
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
            let entries = room.entries();
            let starved_out = if !entries.plain() && !back && entries.ages() {
                let state = (
                    rooms.number(),
                    terms.queue_size,
                    returned,
                    listable,
                    paid.is_some(),
                );
                match File::maybe_starved_ahead(&mut locked, asked, room, state, &mut kept, now) {
                    Ok(out) => out,
                    Err(early) => break 'admit early,
                }
            } else {
                None
            };
            let file = &mut *locked;
            let mut band = entries.only();
            let (on_file, order_on_file, mut full, first, names, deferred_starved, of_entry) =
                match starved_out {
                    Some(ahead) => {
                        band = ahead.band;
                        (
                            None,
                            None,
                            ahead.full,
                            ahead.first,
                            Some(ahead.names),
                            ahead.deferred,
                            ahead.of_entry,
                        )
                    }
                    None => {
                        let on_file = file.held.get_key_value(asked.admission);
                        let order_on_file =
                            on_file.and_then(|(_, held)| held.orders.get_key_value(asked.model));
                        let full = on_file
                            .is_some_and(|(_, held)| held.waiting >= u32::from(terms.queue_size));
                        let first = order_on_file.and_then(|(_, order)| order.first()).copied();
                        let of_entry = if entries.plain() {
                            OfEntry::Unnamed
                        } else {
                            let own = entries.of_band(asked.band);
                            band =
                                own.map_or_else(|| entries.queue_of(asked.band), |own| own.bands.1);
                            if back {
                                OfEntry::Unnamed
                            } else {
                                Held::of_entry(on_file.map(|(_, held)| held), own)
                            }
                        };
                        (on_file, order_on_file, full, first, None, false, of_entry)
                    }
                };
            let mut band_alone = false;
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
            let ahead = back
                || first.is_some_and(|(Reverse(stands), id)| match kept {
                    Some(kept) => (Reverse(stands), id) < (Reverse(band), kept),
                    None => stands >= band,
                });
            // Set the flag first: a load report that frees capacity after the test below
            // reads it and wakes the order.
            room.waits(true);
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
                    None => SpareHeld::take_name(&mut file.spare_held.admission, asked.admission),
                };
                let model = match order_on_file {
                    Some((model, _)) => Arc::clone(model),
                    None => SpareHeld::take_name(&mut file.spare_held.model, asked.model),
                };
                (admission, model)
            });
            let (under, filed_under, charged_cached, charged, held_tokens, starved) =
                paid.take().map_or_else(
                    || {
                        let under = rooms.number();
                        let (gateway, stated) = (asked.gateway, asked.ticket);
                        let minted = asked.minted_under;
                        let (under, word, cached, charged) = match charge {
                            Some((under, cached, true, first)) => (under, minted, cached, first),
                            Some((under, cached, false, _)) => {
                                (under, UNCHARGED, cached, Charged::NONE)
                            }
                            None => {
                                let (word, charged) =
                                    found::filed_under(gateway, stated, under, minted);
                                (under, word, 0, charged)
                            }
                        };
                        (under, word, cached, charged, asked.held_tokens, false)
                    },
                    |paid| {
                        (
                            paid.under,
                            paid.filed_under,
                            paid.cached,
                            paid.charged.only(*paid.admission == *asked.admission),
                            paid.held_tokens,
                            paid.starved(),
                        )
                    },
                );
            let held = file
                .held
                .entry(Arc::clone(&admission))
                .or_insert_with(|| Held {
                    waiting: 0,
                    oversized: false,
                    orders: file.spare_held.orders.take().unwrap_or_default(),
                });
            held.waiting += 1;
            let mut new_order = false;
            let order = held.orders.entry(Arc::clone(&model)).or_insert_with(|| {
                new_order = true;
                Order::from_arrivals(file.spare_held.arrivals.take().unwrap_or_default())
            });
            if new_order {
                if let Some(pace) = file.retained_aged.take(&admission, &model, now) {
                    order.restore_aged(pace);
                }
            }
            order.join((Reverse(band), id), asked);
            if new_order && held.orders.capacity() > SPARE_ORDERS_CAP {
                held.oversized = true;
            }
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
            let seek = if entries.puts_out()
                && (back
                    || put_back(id)
                    || asked.ticket.is_some()
                    || entries.right_of(asked.band).is_none())
            {
                Seek::Ineligible
            } else {
                Seek::Idle
            };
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
                    ordered: now,
                    under,
                    filed_under,
                    counts: Counts::End,
                    starved,
                    seek,
                    held_tokens,
                    charged_cached,
                    charged,
                    waiter,
                },
            );
            if entries.files_apart() && !back && !put_back(id) {
                if entries.puts_out() {
                    let filed = (id, band, wait, !owed, deferred_starved);
                    let res = self.sought_behind(
                        locked,
                        asked,
                        room,
                        rooms.number(),
                        now,
                        filed,
                        deferred_left,
                    );
                    return (res, None);
                }
                if entries.own_filing() {
                    file.lines_up(
                        (id, band),
                        asked,
                        room,
                        (rooms.number(), !deferred_starved),
                        now,
                    );
                } else if !deferred_starved {
                    file.fits_behind(asked, band, room, rooms.number(), now);
                }
            }
            Admitted::Held {
                id,
                max_wait_micros: u32::try_from(wait.as_micros()).unwrap_or(u32::MAX),
                filed: !owed,
            }
        };
        // Decided at once, a returned request ends its dropped ticket: as a turn where it passes,
        // and where it is refused as the close or a ticket handed back ends one on file.
        let mut taken_paid = None;
        if let Some(mut paid) = paid {
            let end = match answer {
                Admitted::Passed { .. } | Admitted::Arrived { .. } | Admitted::Held { .. } => {
                    TicketEnd::Turn
                }
                Admitted::Full { .. } => TicketEnd::Client,
                Admitted::Closed { .. } => TicketEnd::Closed,
            };
            paid.ended(rooms, end, now);
            if matches!(answer, Admitted::Arrived { .. }) {
                taken_paid = asked.ticket.map(|id| (None, id, paid));
            }
        }
        let deferred_left =
            deferred_left.filter(|DeferredSeek(id, _, _)| locked.still_waiting(*id));
        drop(locked);
        self.seek_deferred(deferred_left, now);
        (answer, taken_paid)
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
        mut locked: FileLock<'_>,
        asked: &Asked<'_>,
        room: &dyn Room,
        lent: u64,
        now: Instant,
        (id, band, wait, filed, deferred_starved): (u64, i32, Duration, bool, bool),
        deferred_left: Option<DeferredSeek<R>>,
    ) -> Admitted {
        if room.entries().chooses() {
            locked.lines_up((id, band), asked, room, (lent, !deferred_starved), now);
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

    /// Lock order: the eviction runs with the file's lock released; the list of placed requests has
    /// its own lock, and no caller holds both.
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
            self.seek_with(id, lent, room, seeker, now, false);
        }
    }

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

    #[cold]
    #[inline(never)]
    fn seek_with(
        &self,
        id: u64,
        lent: u64,
        room: &dyn Room,
        mut seeker: Seeker,
        now: Instant,
        scan_open: bool,
    ) {
        loop {
            let (part, pools, band) = seeker;
            let notify_upkeep = match room.put_out_checked(part, pools, band, scan_open) {
                PutOut::Evicted(_) => {
                    #[cfg(feature = "controller")]
                    if let Some((gateway, lease)) = put_out::take_named() {
                        if !self.file.lock().name_out(gateway, lease) {
                            self.tries.untold();
                        }
                    }
                    return;
                }
                PutOut::None => return,
                PutOut::OffPath => true,
                PutOut::Deferred => false,
            };
            #[cfg(test)]
            tests::run_at_the_seek_deferred();
            let mut locked = self.file.lock();
            let file = &mut *locked;
            if file.under != lent {
                return;
            }
            let Some(ticket) = file.tickets.get_mut(&id) else {
                return;
            };
            if ticket.stands != Stands::Waiting || ticket.seek != Seek::Claimed {
                return;
            }
            ticket.seek = Seek::Deferred;
            if notify_upkeep {
                file.turned.defer_ticket(ticket);
                return;
            }
            let Some(next) = file.claim_deferred_seek(id, lent, room, now) else {
                return;
            };
            seeker = next;
        }
    }

    fn seek_deferred_on(&self, id: u64, lent: u64, room: &dyn Room, now: Instant) {
        let seeker = self.file.lock().claim_deferred_seek(id, lent, room, now);
        if let Some(seeker) = seeker {
            self.seek_with(id, lent, room, seeker, now, false);
        }
    }

    pub(super) fn seek_deferred<R: Room>(&self, deferred: Option<DeferredSeek<R>>, now: Instant) {
        if let Some(DeferredSeek(id, lent, room)) = deferred {
            self.seek_deferred_on(id, lent, &room, now);
        }
    }

    fn seek_all<R: Room>(&self, deferred: Vec<DeferredSeek<R>>, now: Instant, scan_open: bool) {
        for DeferredSeek(id, lent, room) in deferred {
            let seeker = self.file.lock().claim_deferred_seek(id, lent, &room, now);
            if let Some(seeker) = seeker {
                self.seek_with(id, lent, &room, seeker, now, scan_open);
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn handed<'a, R: Rooms>(
        &self,
        room: &LoadLimits,
        order: (&str, u8),
        rooms: &'a R,
        now: Instant,
    ) -> (bool, Option<DeferredSeek<R::Room<'a>>>, Wakes) {
        Self::with_load_defer(rooms, || self.handed_inner(room, order, rooms, now))
    }

    fn handed_inner<'a, R: Rooms>(
        &self,
        room: &LoadLimits,
        (model, pools): (&str, u8),
        rooms: &'a R,
        now: Instant,
    ) -> (bool, Option<DeferredSeek<R::Room<'a>>>, Wakes) {
        let lent = rooms.room(room.name(), model, pools);
        let Some(lent) = lent.filter(|lent| lent.number() == room.number()) else {
            return (true, None, Wakes::default());
        };
        rooms.refresh_unobservable(&lent);
        let mut file = self.file.lock();
        let handed = Handed {
            room,
            left: Cell::new(true),
        };
        let prev = file.head_of(room.name(), model);
        let passes = room.hold().entries.passes();
        file.wake(room.name(), model, &handed, passes, rooms.number(), now);
        let taken = !handed.left.get();
        if taken {
            file.arm_promoted_for(room.name(), model, prev, rooms.number());
        }
        let deferred = file
            .deferred_for(room.name(), model, &lent, rooms.number(), now)
            .map(|id| DeferredSeek(id, rooms.number(), lent));
        (taken, deferred, file.into_wakes())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn put_back(&self, back: &PutBack<'_>, rooms: &impl Rooms, now: Instant) -> Back {
        let admission = back.room.name();
        let on = back.lent.unwrap_or(back.room);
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
            held_tokens: back.carried.held_tokens,
        };
        let filed = self.admit(&asked, on, rooms, now);
        let (id, max_wait_micros) = match filed {
            Admitted::Held {
                id,
                max_wait_micros,
                ..
            } => (id, max_wait_micros),
            Admitted::Passed { .. } => return Back::Earlier,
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

    #[cold]
    #[inline(never)]
    pub(crate) fn filed_back(&self, id: u64, back: &PutBack<'_>, rooms: &impl Rooms, now: Instant) {
        Self::with_load_defer(rooms, || self.filed_back_inner(id, back, rooms, now));
    }

    fn filed_back_inner(&self, id: u64, back: &PutBack<'_>, rooms: &impl Rooms, now: Instant) {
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
            let mut locked = self.file.lock();
            let file = &mut *locked;
            let Some(ticket) = file.tickets.get_mut(&id) else {
                return;
            };
            (ticket.under, ticket.charged) = (charged_under, Charged::NONE);
            if charged_under == UNCHARGED {
                ticket.filed_under = UNCHARGED;
            }
            if in_force < file.under {
                return;
            }
            match back.lent {
                None => {
                    let booked = match ticket.stands {
                        Stands::Turned(at, TurnBooking::Room(on) | TurnBooking::Aged(on)) => {
                            let room = rooms.room(admission, back.model, back.pools);
                            let room = room.filter(|room| room.number() == on);
                            room.map(|room| {
                                ticket.stands = Stands::Turned(at, TurnBooking::None);
                                file.turned.booked_turns =
                                    file.turned.booked_turns.saturating_sub(1);
                                (room, ticket.part, ticket.pools)
                            })
                        }
                        _ => None,
                    };
                    if ticket.counts != Counts::Nothing {
                        let (end, waited) =
                            (ticket.counted_as(TicketEnd::Turn), ticket.waited(now));
                        rooms.unheld(admission, ticket.stated, end, waited);
                        ticket.counts = Counts::Nothing;
                    }
                    if ticket.stands == Stands::Waiting {
                        ticket.turn(now, TurnBooking::None);
                        File::tell(&mut file.turned, ticket, id);
                        if let Some(ticket) = file.tickets.get(&id) {
                            let mut emptied = false;
                            if let Some(held) = file.held.get_mut(admission) {
                                if let Some(order) = held.orders.get_mut(back.model) {
                                    order.leave(&(Reverse(ticket.band), id), ticket);
                                    emptied = order.is_empty();
                                }
                                held.waiting = held.waiting.saturating_sub(1);
                            }
                            if emptied {
                                file.drop_empty(admission, back.model, None);
                            }
                        }
                    }
                    file.clear_retained_if_idle();
                    let deferred = booked.and_then(|(room, part, pools)| {
                        release_left((&mut locked, rooms), &room, (part, pools), (true, None));
                        let file = &mut *locked;
                        let passes = room.entries().passes();
                        file.wake(admission, back.model, &room, passes, in_force, now);
                        file.deferred_for(admission, back.model, &room, in_force, now)
                            .map(|id| DeferredSeek(id, in_force, room))
                    });
                    (deferred, None)
                }
                Some(lent) => {
                    if lent.needs_unobservable_recheck() {
                        let refresh = || rooms.refresh_unobservable_limits(lent);
                        locked.unlocked(refresh);
                        if in_force != locked.under {
                            return;
                        }
                    }
                    let file = &mut *locked;
                    File::hand_owed_of(lent, |handed, passes| {
                        let prev = file.head_of(admission, back.model);
                        file.wake(admission, back.model, handed, passes, in_force, now);
                        if !handed.left.get() {
                            file.arm_promoted_for(admission, back.model, prev, in_force);
                        }
                    });
                    let passes = lent.hold().entries.passes();
                    file.wake(admission, back.model, lent, passes, in_force, now);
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

    #[cold]
    #[inline(never)]
    pub(crate) fn trued(&self, id: u64) {
        if let Some(ticket) = self.file.lock().tickets.get_mut(&id) {
            ticket.under = TRUED_UP;
        }
    }

    /// `false` where lent an earlier document than the file last heard put in force: it takes
    /// nothing off, and the caller asks again under the document in force.
    pub(crate) fn give_up_untaken(&self, id: u64, rooms: &impl Rooms, now: Instant) -> bool {
        Self::with_load_defer(rooms, || self.give_up_untaken_inner(id, rooms, now))
    }

    fn give_up_untaken_inner(&self, id: u64, rooms: &impl Rooms, now: Instant) -> bool {
        let deferred = {
            let mut file = self.file.lock();
            if rooms.number() < file.under {
                return false;
            }
            // The count is read first: a wait that read the turn wrote its word ahead of letting
            // the waiter go, and the fence pairs with that letting go so the word is read as
            // written.
            let untaken = |ticket: &Ticket| {
                if Arc::strong_count(&ticket.waiter) != 1 {
                    return false;
                }
                fence(Ordering::Acquire);
                match ticket.stands {
                    Stands::Waiting | Stands::Turned(..) => {
                        !ticket.waiter.taken.load(Ordering::Acquire)
                    }
                    Stands::Closed => false,
                }
            };
            if file.tickets.get(&id).is_some_and(untaken) {
                file.leave(id).and_then(|(mut ticket, emptied)| {
                    ticket.counts = Counts::Nothing;
                    let ended = (TicketEnd::Client, now);
                    File::left((self, &mut file), (&ticket, emptied), ended, rooms, now)
                })
            } else {
                None
            }
        };
        self.seek_deferred(deferred, now);
        true
    }

    pub(crate) fn waiter(&self, id: u64) -> Option<Arc<Waiter>> {
        let file = self.file.lock();
        file.tickets
            .get(&id)
            .map(|ticket| Arc::clone(&ticket.waiter))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn inspect_ticket(
        &self,
        (id, gateway, minted_under): (u64, GatewayId, u64),
        (admission, model, pools): (&str, &str, u8),
        room: &dyn Room,
        rooms: &impl Rooms,
        now: Instant,
    ) -> TicketState {
        #[cfg(test)]
        tests::run_at_the_file();
        let locked = self.file.lock();
        if rooms.number() < locked.under || of_an_older_term(minted_under, locked.led) {
            return TicketState::Continue;
        }
        let Some(t) = locked.tickets.get(&id) else {
            return TicketState::Continue;
        };
        if t.gateway != gateway
            || t.stands == Stands::Closed
            || *t.model != *model
            || t.pools != pools
        {
            return TicketState::Continue;
        }
        match t.stands {
            Stands::Waiting if *t.admission == *admission => {
                let left = t.waiter.deadline.saturating_duration_since(now);
                TicketState::Held(id, u32::try_from(left.as_micros()).unwrap_or(u32::MAX))
            }
            Stands::Turned(_, TurnBooking::Aged(on)) if on == room.number() => {
                TicketState::Reserved(on)
            }
            _ => TicketState::Continue,
        }
    }

    pub(super) fn reserved_room(&self, id: u64, gateway: GatewayId) -> Option<u64> {
        let file = self.file.lock();
        let ticket = file.tickets.get(&id)?;
        let Stands::Turned(_, TurnBooking::Aged(room)) = ticket.stands else {
            return None;
        };
        (ticket.gateway == gateway).then_some(room)
    }

    pub(crate) fn turned_charged(
        &self,
        id: u64,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<TurnCharge> {
        let file = self.file.lock();
        let Some(ticket) = file.tickets.get(&id) else {
            return file
                .charged_here
                .turned_charged(id, admission, model, pools);
        };
        let own = matches!(ticket.stands, Stands::Turned(..))
            && *ticket.model == *model
            && ticket.pools == pools;
        let charged = ticket.filed_under != UNCHARGED;
        let first = ticket.charged.only(*ticket.admission == *admission);
        own.then_some((ticket.under, ticket.charged_cached, charged, first))
    }

    /// Leaves the charge of a held request with its ticket. The first one stays whole for a turn
    /// behind a pushed spec, unless it or a later ask's has a cached part: that part stands alone.
    /// A word made again charged nothing, so the ticket keeps what it has.
    #[cold]
    pub(crate) fn charged(&self, id: u64, word: Charged) {
        if !word.is_first() {
            return;
        }
        let cached = word.cached();
        if cached != 0 {
            self.charged_cached(id, cached);
        } else if !put_back(id) {
            let mut file = self.file.lock();
            let ticket = file.tickets.get_mut(&id);
            if let Some(ticket) = ticket.filter(|t| t.charged_cached == 0 && !t.charged.any()) {
                ticket.charged = word;
            }
        }
    }

    pub(crate) fn charged_cached(&self, id: u64, cached: u32) {
        let mut file = self.file.lock();
        if let Some(ticket) = file.tickets.get_mut(&id) {
            ticket.charged_cached = cached;
            if cached != 0 {
                ticket.charged = Charged::NONE;
            }
        }
    }

    pub(crate) fn take_charged_cached(&self, id: u64) -> Option<u32> {
        let mut file = self.file.lock();
        if let Some(ticket) = file.tickets.get_mut(&id) {
            return Some(std::mem::replace(&mut ticket.charged_cached, 0));
        }
        file.charged_here.take_cached(id)
    }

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

    pub(crate) fn own_under(
        &self,
        id: u64,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<(u64, u64, Charged)> {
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
            Stands::Waiting => *ticket.admission == *admission,
            Stands::Closed => false,
        };
        let first = ticket.charged.only(*ticket.admission == *admission);
        let owns = ticket.gateway == gateway && plan && stands;
        let own = owns.then_some((ticket.under, ticket.filed_under, first));
        found::keep(gateway, id, own);
        own
    }

    pub(crate) fn held_tokens(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u32> {
        let file = self.file.lock();
        let Some(ticket) = file.tickets.get(&id) else {
            return file.charged_here.held_tokens(id, gateway, model);
        };
        let theirs = ticket.gateway == gateway && ticket.stands != Stands::Closed;
        (theirs && *ticket.model == *model).then_some(ticket.held_tokens)
    }

    /// Returns `false` if lent a spec older than the spec in force so the caller can retry under
    /// the active spec; removes nothing then.
    pub(crate) fn give_up(&self, id: u64, rooms: &impl Rooms, now: Instant) -> bool {
        Self::with_load_defer(rooms, || self.give_up_in(id, rooms, now, false))
    }

    pub(crate) fn give_up_deferred(&self, id: u64, rooms: &impl Rooms, now: Instant) -> bool {
        Self::with_load_defer(rooms, || self.give_up_in(id, rooms, now, true))
    }

    fn give_up_in(&self, id: u64, rooms: &impl Rooms, now: Instant, defer: bool) -> bool {
        #[cfg(test)]
        tests::run_at_the_file();
        let deferred = {
            let mut file = self.file.lock();
            if rooms.number() < file.under {
                return false;
            }
            if let Some((ticket, emptied)) = file.leave(id) {
                let ended = (TicketEnd::Client, now);
                let deferred = File::left_in(
                    (self, &mut file),
                    (&ticket, emptied),
                    ended,
                    (rooms, now, defer),
                );
                file.spare_waiters.keep(ticket.waiter);
                deferred
            } else {
                file.charged_here
                    .release(id, GatewayId::LOCAL, TicketEnd::Client, rooms, now);
                None
            }
        };
        self.seek_deferred(deferred, now);
        true
    }

    /// [`Self::give_up`] for the gateway `by`, under a controller, counted as `end`: another
    /// gateway's ticket stays. A wait that ran out counts to this call, or to the ticket's
    /// deadline where that came first; a ticket whose turn came counts as `end` too, its wait to
    /// that turn. `false` if the call was lent an older spec: it removes nothing, and the caller
    /// asks once more under the spec in force.
    #[cfg(feature = "controller")]
    pub(crate) fn give_up_of(
        &self,
        by: GatewayId,
        id: u64,
        end: TicketEnd,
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
                    let until = if end == TicketEnd::Waited {
                        ticket.waiter.deadline.min(now)
                    } else {
                        now
                    };
                    let ended = (end, until);
                    let deferred =
                        File::left((self, &mut file), (&ticket, emptied), ended, rooms, now);
                    file.spare_waiters.keep(ticket.waiter);
                    deferred
                })
            } else {
                file.charged_here.release(id, by, end, rooms, now);
                None
            }
        };
        self.seek_deferred(deferred, now);
        true
    }

    #[cfg(any(test, feature = "controller"))]
    fn attach_turned(
        &self,
        gateway: GatewayId,
        session: Option<u64>,
        replaced: impl FnOnce() -> bool,
    ) -> Option<(Arc<Turned>, Arc<Notify>)> {
        let mut file = self.file.lock();
        if replaced() || session == Some(0) {
            return None;
        }
        let turned = Arc::clone(file.turned.entry(gateway).or_default());
        let wake = match session {
            Some(session) => turned.attach(session)?,
            None => turned.wake(),
        };
        let theirs = gateway != GatewayId::LOCAL;
        let stands = |(&id, ticket): (&u64, &Ticket)| {
            let own = theirs && ticket.gateway == gateway;
            ticket.place(id).filter(|_| own)
        };
        #[cfg(feature = "controller")]
        let named = |turned: &Turned| turned.named_now() != 0;
        #[cfg(not(feature = "controller"))]
        let named = |_: &Turned| false;
        if turned.also(file.tickets.iter().filter_map(stands)) || named(&turned) {
            file.turned.wakes.push(WakeOne::Turned(Arc::clone(&wake)));
        }
        Some((turned, wake))
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn has_turned(&self, gateway: GatewayId) -> bool {
        self.file.lock().turned.get(&gateway).is_some()
    }

    #[cfg(test)]
    pub(crate) fn turned_of(&self, gateway: GatewayId) -> Arc<Turned> {
        self.attach_turned(gateway, None, || false)
            .expect("unconditional attach")
            .0
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn turned_for_session(
        &self,
        gateway: GatewayId,
        session: u64,
    ) -> (Arc<Turned>, Option<Arc<Notify>>) {
        match self.turned_for_session_unless(gateway, session, || false) {
            Some((turned, wake)) => (turned, Some(wake)),
            None => (Arc::default(), None),
        }
    }

    /// Attaches a session notifier unless `replaced` holds under `Tickets::file`, so a superseded
    /// session resuming after `let_go` never recreates a `Turned` entry for a swept gateway.
    #[cfg(feature = "controller")]
    pub(crate) fn turned_for_session_unless(
        &self,
        gateway: GatewayId,
        session: u64,
        replaced: impl FnOnce() -> bool,
    ) -> Option<(Arc<Turned>, Arc<Notify>)> {
        self.attach_turned(gateway, Some(session), replaced)
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn let_go(&self, gateway: GatewayId, rooms: &impl Rooms, now: Instant) -> bool {
        let deferred = {
            let mut file = self.file.lock();
            if rooms.number() < file.under {
                return false;
            }
            let gone = file.held_by(gateway);
            file.charged_here.release_all(gateway, rooms, now);
            File::leave_as_given_up((self, &mut file), (gone, Some(gateway)), rooms, now)
        };
        self.seek_all(deferred, now, true);
        true
    }

    /// `replaced` is checked under the lock, after reading the gateway's tickets and before any
    /// leaves, so no ticket of the newer session leaves here.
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
            File::leave_as_given_up((self, &mut file), (gone, None), rooms, now)
        };
        self.seek_all(deferred, now, true);
        true
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn lead_taken(&self, rooms: &impl Rooms, led: u64, now: Instant) -> bool {
        let mut locked = self.file.lock();
        let file = &mut *locked;
        if rooms.number() < file.under {
            return false;
        }
        if led <= file.led {
            return true;
        }
        file.led = led;
        file.charged_here.keep(&file.tickets, rooms, now);
        File::leave_all((self, &mut locked), rooms, now);
        true
    }

    /// [`Waited::Earlier`] if lent an earlier document than the file last heard put in force:
    /// removes nothing, and the caller asks again under the document in force. [`Waited::Gone`] if
    /// it no longer waits: its turn came first, or it left.
    pub(crate) fn waited(&self, id: u64, rooms: &impl Rooms, now: Instant) -> Waited {
        Self::with_load_defer(rooms, || self.waited_inner(id, rooms, now))
    }

    fn waited_inner(&self, id: u64, rooms: &impl Rooms, now: Instant) -> Waited {
        #[cfg(test)]
        tests::run_at_the_file();
        let (hint, deferred) = {
            let mut file = self.file.lock();
            if rooms.number() < file.under {
                return Waited::Earlier;
            }
            match file.tickets.get(&id).map(|t| (t.stands, t.waiter.read())) {
                Some((Stands::Waiting, _)) => {}
                Some((Stands::Closed, Some(Wait::Expired { retry_after_secs }))) => {
                    if let Some((ticket, _)) = file.leave(id) {
                        file.spare_waiters.keep(ticket.waiter);
                    }
                    return Waited::Hint(retry_after_secs);
                }
                _ => return Waited::Gone,
            }
            let Some((ticket, emptied)) = file.leave(id) else {
                return Waited::Gone;
            };
            let end = (TicketEnd::Waited, ticket.waiter.deadline);
            let deferred = File::left((self, &mut file), (&ticket, emptied), end, rooms, now);
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            let terms = room.map_or(ticket.waiter.terms, |room| room.terms());
            (terms.hint(ticket.waiter.seed), deferred)
        };
        self.seek_deferred(deferred, now);
        Waited::Hint(hint)
    }

    /// Every ticket on file is counted here as closed, a granted turn not yet taken up too, so its
    /// later give-up or take-up counts nothing.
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
                    rooms.unheld(&ticket.admission, ticket.stated, TicketEnd::Closed, waited);
                }
                None => {}
            }
            ticket.counts = Counts::Nothing;
            if ticket.stands == Stands::Waiting {
                let terms = room.map_or(ticket.waiter.terms, |room| room.terms());
                let hint = u32::from(terms.hint(ticket.waiter.seed));
                ticket.stands = Stands::Closed;
                ticket.waiter.mark(CLOSED | hint << 8);
                if Arc::strong_count(&ticket.waiter) > 1 {
                    file.turned
                        .wakes
                        .push(WakeOne::Waiter(Arc::clone(&ticket.waiter)));
                }
                ended += 1;
            }
        }
        file.each_order((rooms, None), |_, _, _, room| {
            if let Some(room) = room {
                room.waits(false);
            }
        });
        file.held.clear();
        file.retained_aged.0.clear();
        let _ = file.turned.take_deferred();
        let _ = file.turned.take_stale();
        file.shrink_empty_held();
        file.spare_held.clear();
        first.then_some(ended)
    }

    /// Held from a later spec's store to its push: meanwhile no request of that spec files a
    /// ticket and no order is woken.
    pub(crate) fn pushing(&self) -> Pushing<'_> {
        Pushing(self.file.lock())
    }

    /// A later spec is in force. A ticket keeps its place if that spec's admission of its name
    /// still queues its stated band for its model; the new load limits then decide its turn.
    /// If the spec gives the band another queue, a waiting ticket is refiled there by its
    /// arrival ([`Order::refiled`]). The new load limits count no worker until a request asks
    /// for the model's list, so one such ticket per upkeep gets its turn with nothing booked, and
    /// its request asks for the list ([`Room::unlisted`]). Any other waiting ticket gets its
    /// turn at once, with nothing booked: the new spec decides its request without holding it.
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
    fn applied(locked: &mut FileLock<'_>, rooms: &impl Rooms, now: Instant) {
        let file = &mut **locked;
        (rooms.number() > file.under).then(|| file.turned.take_stale());
        file.under = file.under.max(rooms.number());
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
                let queue = room.entries().queue_of(ticket.stated);
                if queue != ticket.band && ticket.stands == Stands::Waiting {
                    let order = moves.entry((ticket.admission.clone(), ticket.model.clone()));
                    order.or_default().push((ticket.band, id, queue));
                    ticket.band = queue;
                }
                continue;
            }
            if ticket.counts != Counts::Nothing {
                let (end, waited) = (ticket.counted_as(TicketEnd::Turn), ticket.waited(now));
                rooms.unheld(&ticket.admission, ticket.stated, end, waited);
                ticket.counts = Counts::Nothing;
            }
            if ticket.stands == Stands::Waiting {
                ticket.turn(now, TurnBooking::None);
                File::tell(&mut file.turned, ticket, id);
            }
        }
        let (tickets, retained, booked) = (
            &file.tickets,
            &mut file.retained_aged,
            file.turned.booked_turns,
        );
        file.held.retain(|admission, held| {
            held.orders.retain(|model, order| {
                let left = u32::try_from(order.keep_waiting(tickets)).unwrap_or(u32::MAX);
                held.waiting = held.waiting.saturating_sub(left);
                if order.is_empty() {
                    if let Some(pace) = order.take_aged().filter(|_| booked > 0) {
                        retained.keep(admission, Arc::clone(model), pace, Some(now));
                    }
                    return false;
                }
                true
            });
            if held.orders.is_empty() {
                debug_assert_eq!(held.waiting, 0);
                return false;
            }
            if held.orders.capacity() > HELD_SHRINK_CAP
                && held.orders.len() * 4 < held.orders.capacity()
            {
                held.orders.shrink_to_fit();
            }
            true
        });
        for ((admission, model), moves) in moves {
            let held = file.held.get_mut(&admission);
            let order = held.and_then(|held| held.orders.get_mut(&model));
            debug_assert!(order.is_some(), "a waiting ticket's order stands");
            if let Some(order) = order {
                order.refiled(moves, &file.tickets);
            }
        }
        file.charged_here.applied(rooms, now);
        file.sized_again(rooms);
        if !file.retained_aged.0.is_empty() {
            let mut live = FxHashMap::default();
            for t in file
                .tickets
                .values()
                .filter(|_| file.turned.booked_turns > 0)
            {
                let Some(on) = t.booked_room() else { continue };
                let key = (&*t.admission, &*t.model);
                if file.retained_aged.contains(key.0, key.1) && !live.contains_key(&key) {
                    if let Some(r) = rooms
                        .room(key.0, key.1, t.pools)
                        .filter(|r| r.number() == on)
                    {
                        live.insert(key, r);
                    }
                }
            }
            file.retained_aged.retain(|adm, model, pace| {
                live.get(&(adm, model)).is_some_and(|r| {
                    pace.prune(Some(r.entries()));
                    !pace.expired(now)
                })
            });
        }
        let _ = File::wake_all(locked, rooms, now, WakeOrders::All);
        let file = &mut **locked;
        file.shrink_empty_held();
        file.spare_held.clear();
    }

    pub(crate) fn reported(&self, rooms: &impl Rooms, now: Instant) {
        self.wake_orders(rooms, now, WakeOrders::Reported);
    }

    pub(crate) fn woken(&self, rooms: &impl Rooms, now: Instant) {
        self.wake_orders(rooms, now, WakeOrders::Woken);
    }

    pub(crate) fn wake_deferred_orders(&self, rooms: &impl Rooms, now: Instant) {
        self.wake_orders(rooms, now, WakeOrders::Deferred);
    }

    fn wake_orders(&self, rooms: &impl Rooms, now: Instant, wake: WakeOrders) {
        Self::with_load_defer(rooms, || self.wake_orders_inner(rooms, now, wake));
    }

    fn wake_orders_inner(&self, rooms: &impl Rooms, now: Instant, wake: WakeOrders) {
        #[cfg(test)]
        tests::run_at_the_file();
        let deferred = {
            let mut file = self.file.lock();
            if file.tickets.is_empty() && !(wake.off_path() && file.turned.has_stale()) {
                let _ = file.turned.take_deferred();
                return;
            }
            File::wake_all(&mut file, rooms, now, wake)
        };
        self.seek_all(deferred, now, wake.off_path());
    }

    /// Wakes only `room`'s order for `model` when `rooms` is still the spec in force.
    pub(crate) fn wake_one(&self, on: (&Arc<LoadLimits>, &str), rooms: &impl Rooms, at: Instant) {
        Self::with_load_defer(rooms, || self.wake_one_inner(on, rooms, at));
    }

    fn wake_one_inner(&self, on: (&Arc<LoadLimits>, &str), rooms: &impl Rooms, at: Instant) {
        #[cfg(test)]
        {
            tests::run_at_the_file();
            tests::run_at_the_wake_one();
        }
        let (room, model) = on;
        let under = rooms.number();
        let deferred = {
            let mut file = self.file.lock();
            if under != file.under || !room.has_waiters() {
                return;
            }
            let admission = room.name();
            let mut has_waiting = file.order_has_waiting(admission, model);
            if has_waiting && room.needs_unobservable_recheck() {
                file.unlocked(|| rooms.refresh_unobservable_limits(room));
                if under != file.under || !room.has_waiters() {
                    return;
                }
                has_waiting = file.order_has_waiting(admission, model);
            }
            if !has_waiting {
                room.waits(false);
                return;
            }
            let passes = room.entries().passes();
            file.wake(admission, model, &**room, passes, under, at);
            file.deferred_for(admission, model, &**room, under, at)
                .map(|id| DeferredSeek(id, under, Arc::clone(room)))
        };
        self.seek_deferred(deferred, at);
    }

    /// Every order is woken here, since no load-limit event fires on time alone.
    pub(crate) fn sweep(&self, rooms: &impl Rooms, now: Instant) {
        Self::with_load_defer(rooms, || self.sweep_inner(rooms, now));
    }

    fn sweep_inner(&self, rooms: &impl Rooms, now: Instant) {
        let deferred = {
            let mut file = self.file.lock();
            file.charged_here.expire(rooms, now);
            if file.tickets.is_empty() && !file.turned.has_stale() {
                file.retained_aged.0.clear();
                file.shrink_empty_held();
                file.spare_held.clear();
                return;
            }
            if rooms.number() < file.under {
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
            let gone: Vec<_> = gone.into_iter().filter_map(|id| file.leave(id)).collect();
            let gone = gone.into_iter().map(|(ticket, _)| {
                let end = match ticket.stands {
                    Stands::Turned(..) => TicketEnd::Abandoned,
                    Stands::Waiting | Stands::Closed => TicketEnd::Waited,
                };
                ((end, ticket.waiter.deadline), ticket)
            });
            let mut deferred = drain_left((self, &mut file), gone, (rooms, now));
            for seek in File::wake_all(&mut file, rooms, now, WakeOrders::All) {
                if !deferred
                    .iter()
                    .any(|DeferredSeek(d_id, _, _)| *d_id == seek.0)
                {
                    deferred.push(seek);
                }
            }
            deferred.retain(|DeferredSeek(id, _, _)| file.still_waiting(*id));
            if !file.retained_aged.0.is_empty() {
                file.retained_aged.retain(|_, _, pace| !pace.expired(now));
                if file.turned.booked_turns == 0 {
                    file.retained_aged.0.clear();
                } else if !file.retained_aged.0.is_empty() {
                    let file = &mut *file;
                    let booked: FxHashSet<(&str, &str)> = file
                        .tickets
                        .values()
                        .filter(|t| t.booked_room().is_some())
                        .map(|t| (&*t.admission, &*t.model))
                        .filter(|&(adm, model)| file.retained_aged.contains(adm, model))
                        .collect();
                    file.retained_aged
                        .retain(|adm, model, _| booked.contains(&(adm, model)));
                }
            }
            file.shrink_empty_held();
            if file.tickets.is_empty() {
                file.spare_held.clear();
            }
            deferred
        };
        self.seek_all(deferred, now, true);
    }

    pub(crate) fn waiting(&self) -> Vec<(Arc<str>, u32)> {
        let file = self.file.lock();
        let held = file.held.iter();
        held.map(|(admission, held)| (Arc::clone(admission), held.waiting))
            .collect()
    }
}

/// Ensures a leaving ticket's booked turn, unbook latch hold, and empty-order
/// `WAITS` flag are still released if a non-`load()` panic unwinds a refresh.
struct LeftCleanup<'a, R: Room> {
    room: &'a R,
    part: Part,
    pools: u8,
    unbook: bool,
    unbook_hold: bool,
    clear_waits: Option<(&'a Tickets, &'a Ticket, u64)>,
}

fn drain_left<'a, R: Rooms>(
    (own, file): (&Tickets, &mut FileLock<'_>),
    gone: impl IntoIterator<Item = ((TicketEnd, Instant), Ticket)>,
    (rooms, now): (&'a R, Instant),
) -> Vec<DeferredSeek<R::Room<'a>>> {
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};

    use crate::engine::framework;
    let (mut deferred, mut panic) = (Vec::<DeferredSeek<_>>::new(), None);
    for (end, ticket) in gone {
        let emptied = !file.order_has_waiting(&ticket.admission, &ticket.model);
        let f = AssertUnwindSafe(|| {
            if panic.is_some() {
                File::release_ticket((own, file), (&ticket, emptied), end, (rooms, false));
                None
            } else {
                File::left((own, file), (&ticket, emptied), end, rooms, now)
            }
        });
        match catch_unwind(f) {
            Ok(Some(seek)) if !deferred.iter().any(|d| d.0 == seek.0) => deferred.push(seek),
            Err(err) if panic.is_none() => panic = Some(err),
            Err(err) => file.unlocked(|| framework::release(err)),
            Ok(_) => {}
        }
        file.spare_waiters.keep(ticket.waiter);
    }
    panic.map_or(deferred, |err| resume_unwind(err))
}

fn release_left<'a, 'b, R: Rooms>(
    (locked, rooms): (&mut FileLock<'_>, &'a R),
    room: &'b R::Room<'a>,
    (part, pools): (Part, u8),
    (unbook, clear_waits): (bool, Option<(&'b Tickets, &'b Ticket, u64)>),
) -> bool {
    if !rooms.needs_unobservable_refresh(room) {
        unbook.then(|| room.unbook(part, pools));
        return false;
    }
    locked.unlocked(|| {
        let mut c = LeftCleanup {
            room,
            part,
            pools,
            unbook,
            unbook_hold: false,
            clear_waits,
        };
        rooms.refresh_unobservable(room);
        if std::mem::take(&mut c.unbook) {
            c.unbook_hold = room.begin_unbook_hold();
            room.unbook(part, pools);
            rooms.refresh_unobservable(room);
            std::mem::take(&mut c.unbook_hold).then(|| room.end_unbook_hold());
        }
        c.clear_waits = None;
    });
    true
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
        } else if self.clear_waits.is_some() && self.room.begin_unbook_hold() {
            // Invalidate cached unobservable capacity before clearing `WAITS` so stale `free`
            // cannot reopen the latch.
            self.room.mark_unobservable_stale();
            self.room.end_unbook_hold();
        }
        if held {
            self.room.end_unbook_hold();
        }
        if let Some((tickets, ticket, under)) = self.clear_waits {
            let file = tickets.file.lock();
            if under == file.under && !file.order_has_waiting(&ticket.admission, &ticket.model) {
                self.room.waits(false);
            }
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

    fn needs_unobservable_refresh(&self, room: &Arc<LoadLimits>) -> bool {
        room.needs_unobservable_recheck()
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

    fn refresh_stale_unobservable(&self, refreshed: &mut FxHashSet<u64>) {
        if let Some(admitted) = self.spec.engine().admitted() {
            admitted.recheck_stale_unobservable(refreshed);
        }
    }

    fn reads_in_flight(&self) -> bool {
        self.spec
            .engine()
            .admitted()
            .is_some_and(|admitted| admitted.reads_in_flight())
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

/// Dropped while it waits, polled or not, it gives the ticket up.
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
    /// The give-up guard is made at this call, not at the first poll, so a future dropped unpolled
    /// still gives the ticket up.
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
                Wait::Expired { retry_after_secs } => {
                    self.given_up(id);
                    Turn::Waited { retry_after_secs }
                }
                Wait::Late => match self.waited(id) {
                    Some(retry_after_secs) => Turn::Waited { retry_after_secs },
                    None => match waiter.read() {
                        // Its turn came or the file closed as its timeout ran out.
                        Some(Wait::Now) => {
                            waiter.take();
                            Turn::Now
                        }
                        Some(Wait::Closed { retry_after_secs }) => {
                            self.given_up(id);
                            Turn::Closed { retry_after_secs }
                        }
                        Some(Wait::Expired { retry_after_secs }) => {
                            self.given_up(id);
                            Turn::Waited { retry_after_secs }
                        }
                        None | Some(Wait::Late) => Turn::Waited {
                            retry_after_secs: waiter.hint(),
                        },
                    },
                },
            }
        }
    }

    fn waited(&self, id: u64) -> Option<u16> {
        let now = Instant::now();
        loop {
            match self.tickets.waited(id, &*self.in_force(), now) {
                Waited::Earlier => continue,
                Waited::Hint(hint) => return Some(hint),
                Waited::Gone => return None,
            }
        }
    }

    pub(super) fn given_up(&self, id: u64) {
        #[cfg(feature = "follower")]
        if self.asked_ended(id, Some(ReleaseReason::Abandoned)) {
            return;
        }
        let now = Instant::now();
        until_taken(|| self.tickets.give_up(id, &*self.in_force(), now));
    }

    pub(super) fn given_up_deferred(&self, id: u64) {
        #[cfg(feature = "follower")]
        if self.asked_ended(id, Some(ReleaseReason::Abandoned)) {
            return;
        }
        let now = Instant::now();
        until_taken(|| self.tickets.give_up_deferred(id, &*self.in_force(), now));
    }

    /// Gives up ticket `id` for `gateway`, by `reason`: `Expired` counts `waited`, any other
    /// counts `client`. Another gateway's ticket stays, and so does one no longer on file. If a
    /// spec change lands between this call's read of the spec and the file's lock, it asks once
    /// more under the spec in force.
    #[cfg(feature = "controller")]
    pub(crate) fn given_up_by(&self, gateway: GatewayId, id: u64, reason: ReleaseReason) {
        let now = Instant::now();
        let end = match reason {
            ReleaseReason::Expired => TicketEnd::Waited,
            _ => TicketEnd::Client,
        };
        once_more(|| {
            self.tickets
                .give_up_of(gateway, id, end, &*self.in_force(), now)
        });
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn has_turned(&self, gateway: GatewayId) -> bool {
        self.tickets.has_turned(gateway)
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn turned_of(&self, gateway: GatewayId) -> Arc<Turned> {
        self.tickets.turned_of(gateway)
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn turned_for_session(
        &self,
        gateway: GatewayId,
        session: u64,
    ) -> (Arc<Turned>, Option<Arc<Notify>>) {
        self.tickets.turned_for_session(gateway, session)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn turned_for_session_unless(
        &self,
        gateway: GatewayId,
        session: u64,
        replaced: impl FnOnce() -> bool,
    ) -> Option<(Arc<Turned>, Arc<Notify>)> {
        self.tickets
            .turned_for_session_unless(gateway, session, replaced)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn let_go(&self, gateway: GatewayId) {
        let now = Instant::now();
        once_more(|| self.tickets.let_go(gateway, &*self.in_force(), now));
    }

    #[cfg(feature = "controller")]
    pub(crate) fn let_go_unless(&self, gateway: GatewayId, replaced: impl Fn() -> bool) {
        let now = Instant::now();
        once_more(|| {
            self.tickets
                .let_go_unless(gateway, &*self.in_force(), now, &replaced)
        });
    }

    #[cfg(feature = "controller")]
    pub(crate) fn lead_taken(&self, led: u64) {
        let now = Instant::now();
        until_taken(|| self.tickets.lead_taken(&*self.in_force(), led, now));
        self.affinity.keep(&[]);
    }

    /// Drops held tickets on leadership loss while keeping charges and blocking late
    /// decisions of that ended term without overflowing `LeaseId::OWN` at `TERM_CEILING - 1`.
    #[cfg(feature = "controller")]
    pub(crate) fn lead_left(&self, term: u64) {
        if term == 0 {
            return;
        }
        self.lead_taken((term << LeaseId::MINTED_UNDER) | 1);
    }

    pub(super) fn close_tickets(&self) {
        let in_force = self.in_force();
        let own = self.tickets.close(&*in_force, Instant::now());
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
        #[cfg(feature = "controller")]
        self.tickets.tries.say(None);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn named_sent(&self, frames: usize) {
        let frames = u64::try_from(frames).unwrap_or(u64::MAX);
        self.tickets.tries.sent(frames);
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn tries(&self) -> [u64; 3] {
        let [sent, put_out, lost, _] = self.tickets.tries.read();
        [sent, put_out, lost]
    }

    #[cfg(all(test, feature = "controller"))]
    pub(crate) fn untold(&self) -> u64 {
        let [.., untold] = self.tickets.tries.read();
        untold
    }

    #[cfg(feature = "controller")]
    pub(super) fn say_tries(&self, now: Instant) {
        self.tickets.tries.say(Some(now));
    }
}

#[cfg(feature = "controller")]
fn once_more(ask: impl Fn() -> bool) {
    if !ask() {
        ask();
    }
}

/// An ask is not taken where a push put a later document in force between its read and the file's
/// lock.
pub(super) fn until_taken(ask: impl Fn() -> bool) {
    while !ask() {}
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/tickets/tests.rs"]
pub(super) mod tests;
