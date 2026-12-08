//! A host's side of a request that an arrival may put out
//! (`can_preempt`): the placing call that takes the wait
//! ([`InProcess::preemptible`]), the wait ([`Preemptible`]), and what the
//! engine keeps of a listed request until its placement ends
//! ([`Listings`]).
//!
//! An admission whose queues state the right keeps a list of
//! the requests it placed
//! ([`List`](crate::engine::framework::admission::put_out::List)). A
//! request is listed only by its host's word: a host that never takes the
//! wait has no request put out. The word is the call itself, so a
//! placement holds no byte of it, and a request that no admission holds
//! runs none of this.
//!
//! The admission step sits deep inside the placing call, and hands
//! nothing back beside its answer. So the calling thread keeps the word
//! across the call: the entry says that its host consents, the step
//! leaves the request it passed under that request's own seed
//! ([`offer`]), and the entry lists the request that the call placed, by
//! the offer of its seed alone. A request that a stage places from inside
//! the call is another call's: its offer lists nothing here.
//!
//! A listing ends where its request's placement ends, whatever its host
//! does with the wait. The engine keeps each listing by the number of its
//! request's lease, and the lease's last word ends it. Where an arrival
//! put the request out, that word hands the request's room on, once.

use std::{
    cell::{Cell, RefCell},
    fmt,
    future::poll_fn,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::{unplaced::Unplaced, InProcess};
use crate::{
    engine::{
        decision::{ShedReason, Target, ADMISSION_PREEMPTED},
        decision_engine::HeldDecision,
        framework::admission::{put_out::Listed, LoadLimits, Part},
    },
    tracking::{
        lease::{Said, Side},
        placement::Placement,
    },
};

thread_local! {
    /// Whether the host of the placing call that the calling thread runs
    /// takes the wait. A thread that runs no such call reads `false`.
    static CONSENTS: Cell<bool> = const { Cell::new(false) };
    /// The requests that the admission step passed inside that call
    /// ([`offer`]), until the entry takes its own.
    static OFFERED: RefCell<Vec<Offer>> = const { RefCell::new(Vec::new()) };
}

/// A request that its admission passed, as the step leaves it for the
/// entry: the load limits that list it, its part with the pools that part
/// books, its band, and the seed of its placing call.
struct Offer {
    room: Arc<LoadLimits>,
    part: Part,
    pools: u8,
    band: i32,
    seed: u64,
}

/// Leaves a request of `band` that `load_limits` passed for the entry that
/// the calling thread runs its placing call through: its part `part` stands
/// booked on the pools `pools`, and `seed` is the seed of its placing call.
/// Nothing is left where the thread runs no such call, where the load
/// limits keep no list, or for a band that lies under no entry with the
/// right. The step calls it where a first ask fits, and a ticket where its
/// request takes the turn up.
///
/// A request that a stage places from inside the call leaves its own
/// offer too. The entry tells them apart by the seed.
pub(super) fn offer(load_limits: &LoadLimits, part: Part, pools: u8, band: i32, seed: u64) {
    if !CONSENTS.get() {
        return;
    }
    if !load_limits
        .put_out_list()
        .is_some_and(|list| list.holds(band))
    {
        return;
    }
    let Some(room) = load_limits.listing() else {
        return;
    };
    let offer = Offer {
        room,
        part,
        pools,
        band,
        seed,
    };
    OFFERED.with_borrow_mut(|left| left.push(offer));
}

/// The word of a host that takes the wait, for as long as its placing call
/// runs. The value keeps what the thread held where the call began: a call
/// made from inside another keeps the outer call's word and its offers
/// apart, and both stand again where the value drops, at the call's end
/// and where the call unwinds.
struct Consent {
    /// The thread's word where the call began.
    outer: bool,
    /// How many offers stood where the call began: the outer calls' own.
    from: usize,
}

impl Consent {
    fn given() -> Self {
        Self {
            outer: CONSENTS.replace(true),
            from: OFFERED.with_borrow(Vec::len),
        }
    }

    /// Ends the word at the call's end: the offer that bears `seed`, of
    /// those the step left inside the call. Every other offer of the call
    /// is let go: it is of a request placed from inside this one, and no
    /// call lists it.
    fn left(self, seed: Option<u64>) -> Option<Offer> {
        let from = self.from;
        OFFERED.with_borrow_mut(|left| {
            let mut own = left.drain(from.min(left.len())..);
            own.find(|offer| Some(offer.seed) == seed)
        })
    }
}

impl Drop for Consent {
    fn drop(&mut self) {
        // A call that unwound behind the step's word leaves its offers
        // here: no later call of the thread lists them.
        CONSENTS.set(self.outer);
        OFFERED.with_borrow_mut(|left| left.truncate(self.from));
    }
}

/// How many locks the engine's listings stand under.
const SHARDS: usize = 16;

/// One listing as the engine keeps it for the end of its request's
/// placement: the load limits whose list holds the request, and the request
/// as listed.
#[derive(Debug)]
struct Listing {
    room: Arc<LoadLimits>,
    listed: Arc<Listed>,
    /// Whether an earlier word of the request's lease left its room owed:
    /// a pair that is given up says its sides' ends one by one, and each
    /// offers the room again ([`InProcess::lease_said`]).
    owes: bool,
}

/// What the engine keeps of the requests it listed, by the number of each
/// one's lease. A listing ends where its request's placement ends,
/// whatever its host does with the wait: a host may keep the wait past the
/// placement, and no arrival puts out a request whose placement is gone.
///
/// The entry that takes a host's wait keeps a listing here
/// ([`InProcess::preemptible`]). The lease's last word takes it out
/// ([`InProcess::lease_said`]), and so does the wait's drop where nobody
/// put the request out. A word of a lease reads one count ahead of any
/// lock: an engine that lists nothing takes none.
#[derive(Debug, Default)]
pub(super) struct Listings {
    /// How many listings stand.
    kept: AtomicUsize,
    shards: [Mutex<FxHashMap<u64, Listing>>; SHARDS],
}

impl Listings {
    /// The shard of the lease `lease`: a lease's number counts up, so
    /// leases that come together take different ones.
    fn of(&self, lease: u64) -> Option<&Mutex<FxHashMap<u64, Listing>>> {
        let at = usize::try_from(lease % SHARDS as u64).ok()?;
        self.shards.get(at)
    }

    /// Keeps the listing `listed` of `room` under the lease `lease`: the
    /// listing that stood under that number, where one did.
    fn keep(&self, lease: u64, room: &Arc<LoadLimits>, listed: &Arc<Listed>) -> Option<Listing> {
        let listing = Listing {
            room: Arc::clone(room),
            listed: Arc::clone(listed),
            owes: false,
        };
        self.put(lease, listing)
    }

    /// Puts `listing` under the lease `lease`: the listing that stood under
    /// that number, where one did.
    fn put(&self, lease: u64, listing: Listing) -> Option<Listing> {
        let before = self.of(lease)?.lock().insert(lease, listing);
        if before.is_none() {
            self.kept.fetch_add(1, Ordering::Relaxed);
        }
        before
    }

    /// Takes the listing under `lease` out: `None` where none stands.
    fn take(&self, lease: u64) -> Option<Listing> {
        if self.kept.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let taken = self.of(lease)?.lock().remove(&lease);
        if taken.is_some() {
            self.kept.fetch_sub(1, Ordering::Relaxed);
        }
        taken
    }

    /// Drops each listing that owes its room: the upkeep's pass, behind
    /// the pass that offers every owed room again. A pair that is given up
    /// says its last word in the call that says its first, so a listing
    /// that still waits for a next word here waits for none. One load where
    /// the engine keeps no listing.
    pub(super) fn swept(&self) {
        if self.kept.load(Ordering::Relaxed) == 0 {
            return;
        }
        for shard in &self.shards {
            let mut listings = shard.lock();
            let before = listings.len();
            listings.retain(|_, listing| !listing.owes);
            self.kept
                .fetch_sub(before - listings.len(), Ordering::Relaxed);
        }
    }

    /// How many listings stand.
    #[cfg(test)]
    pub(super) fn kept(&self) -> usize {
        self.kept.load(Ordering::Relaxed)
    }
}

/// A placed request that an arrival may put out, as its host holds it.
///
/// The host keeps the value beside the request. It tells the engine the
/// first byte of the answer ([`Self::first_byte`]), and waits for the
/// request being put out ([`Self::preempted`]). Until the first byte the
/// engine reads the request as one that sent none.
///
/// The request leaves the list where its placement ends, whatever its host
/// does with this value: dropping the value takes it off the list too.
/// Where the request was put out, the end of its placement hands its room
/// to the tickets that wait, in that call. A host may let the value go
/// ahead of that end or behind it.
#[must_use = "dropping the wait takes the request off the list of those an arrival may put out"]
pub struct Preemptible {
    engine: &'static InProcess,
    room: Arc<LoadLimits>,
    listed: Arc<Listed>,
    /// The number of the request's lease: the engine keeps the listing
    /// under it.
    lease: u64,
}

impl fmt::Debug for Preemptible {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut shown = f.debug_struct("Preemptible");
        shown.field("listed", &self.listed).finish_non_exhaustive()
    }
}

impl Preemptible {
    /// The first byte of the request's answer is about to go: `true` where
    /// it may go. From then on no arrival puts the request out. `false`
    /// where an arrival put the request out first: its host sends no byte,
    /// and answers by what [`Self::preempted`] ends with.
    ///
    /// One compare-and-swap against the engine's own decides, so exactly
    /// one of the two wins. A host that asks again reads the same answer,
    /// and so does one that asks behind the end of the placement.
    #[must_use]
    pub fn first_byte(&self) -> bool {
        let list = self.room.put_out_list();
        list.is_none_or(|list| list.first_byte(&self.listed))
    }

    /// Ends where an arrival puts the request out, with the refusal its
    /// host answers by: the kind
    /// [`Refusal::Preempted`](super::unplaced::Refusal::Preempted), under a
    /// retry hint of one second. The host ends its call to the worker, as
    /// it ends any request it gives up, and ends the placement.
    ///
    /// It never ends for a request whose first byte went, or whose
    /// placement ended: its host selects it beside the request's own work.
    pub async fn preempted(&self) -> Unplaced {
        poll_fn(|cx| self.listed.poll_put_out(cx)).await;
        Unplaced::Shed {
            reason: ShedReason::Saturated,
            emptied_by: ADMISSION_PREEMPTED,
            retry_after_secs: 1,
            side: None,
        }
    }
}

impl Drop for Preemptible {
    fn drop(&mut self) {
        let Some(list) = self.room.put_out_list() else {
            return;
        };
        // A request that an arrival put out keeps its listing with the
        // engine: the end of its placement hands its room on. Any other
        // leaves the list here, and the engine keeps it no longer: a room
        // that stands owed behind that end is the upkeep's from here.
        if !list.let_go(&self.listed) {
            drop(self.engine.listings.take(self.lease));
        }
    }
}

impl InProcess {
    /// Runs `placing`, one placing call of this engine on the calling
    /// thread, for a host that takes the wait for its request being put
    /// out: the call's answer, and that wait where the engine listed the
    /// request.
    ///
    /// A queue of an admission's scheduler may give its bands the right to
    /// put one placed request of a lower band out, where that request has
    /// sent no byte of its answer (`can_preempt`). Calling through this
    /// entry is the host's consent: a request placed by any other call is
    /// never put out.
    ///
    /// The wait is `None` for a request that the call did not place, and
    /// for one that nobody may put out: no admission of the spec in force
    /// holds its band, its admission's entries state no such right, no
    /// entry with the right lies over its band, or no part of it stands
    /// booked. A host that reads `None` owes no word of the request's
    /// first byte.
    ///
    /// `placing` makes its placing call on the thread that runs it, and
    /// hands the answer back: the engine reads the word of the consent
    /// across that call. A request that a stage places from inside the
    /// call is not the call's own, and is listed by a call of its own
    /// alone.
    ///
    /// Under a spec whose admissions state no such right the entry makes
    /// the plain call behind one load ([`Self::can_preempt`]), and the
    /// thread keeps no word. The call's answer comes back beside the wait,
    /// which costs its host some fifty instructions a request there,
    /// counted with Callgrind. A host that asks [`Self::can_preempt`] first,
    /// and makes the plain call where it reads `false`, pays the one load
    /// alone.
    pub fn preemptible<'a>(
        &'static self,
        placing: impl FnOnce() -> Result<Placement<'a>, Unplaced>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<Preemptible>) {
        if !self.can_preempt() {
            return (placing(), None);
        }
        let consent = Consent::given();
        let placed = placing();
        // The call's own request by its seed, and the lease it holds. A
        // request that the call did not place, or placed under no lease, is
        // listed nowhere: a listing ends at its lease's last word.
        let own = placed.as_ref().ok().and_then(Placement::seed_and_lease);
        let left = consent.left(own.map(|(seed, _)| seed));
        let wait = left.zip(own).and_then(|(offer, (_, lease))| {
            let list = offer.room.put_out_list()?;
            let listed = list.list(offer.part, offer.pools, offer.band)?;
            // No lease's number is given twice: a listing that stood under
            // this one is of a lease that ended with no word.
            if let Some(before) = self.listings.keep(lease, &offer.room, &listed) {
                self.ended(&before, None);
            }
            Some(Preemptible {
                engine: self,
                room: offer.room,
                listed,
                lease,
            })
        });
        (placed, wait)
    }

    /// One word of the lease that `held` holds was told, under a document
    /// that lists the placed requests, or of a lease that an earlier
    /// document issued. A send ends nothing. Any other word ends the
    /// listing of the lease's request: a single's end or release is its
    /// last word. A pair's guard lends no state of its sides, so the first
    /// end of either side ends the pair's listing: from there the pair runs
    /// on, and nobody puts it out.
    ///
    /// Where an arrival put the request out, its room goes on here, behind
    /// the telling ([`Self::ended`]): the word ended a booking, and the
    /// counts heard the end of a send. A pair that is given up says its
    /// sides' ends one by one, and the side that still stands holds a part
    /// of the room. So a pair whose room no ticket took keeps its listing
    /// for its next word, which offers the room again.
    ///
    /// One load where the engine keeps no listing.
    pub(super) fn lease_said(&self, held: &HeldDecision<'_>, said: Said) {
        if matches!(said, Said::Dispatched(..)) {
            return;
        }
        let lease = held.lease.id.0;
        let Some(mut listing) = self.listings.take(lease) else {
            return;
        };
        if self.ended(&listing, Some(held.target)) && held.lease.side != Side::Single {
            listing.owes = true;
            drop(self.listings.put(lease, listing));
        }
    }

    /// The placement of a listed request ended, or a side of a pair's did.
    /// One that could still be put out leaves the list. One that an arrival
    /// put out hands its room to its order of tickets, in this call
    /// ([`tickets::Tickets::handed`](super::tickets::Tickets::handed)):
    /// once, whatever its host does with the wait. It answers whether the
    /// room stands owed: no ticket took it here, and the upkeep's pass
    /// offers it again.
    ///
    /// The end of a send moves no load limit's use: a request that was
    /// sent stands in its workers' parts until they are restated. So the
    /// workers that `went` names, the request's target, are restated first
    /// ([`Admitted::restated_of`]), and the order is judged by sums that
    /// read what the request left no more. Nothing is booked in the place
    /// of another part: the one booking is tried against every sum, as any
    /// booking is.
    ///
    /// A listing that owes takes one owed room back first, and offers that.
    /// Where the upkeep's pass handed the room on meanwhile, nothing is
    /// offered twice.
    ///
    /// [`Admitted::restated_of`]: crate::engine::framework::admission::Admitted::restated_of
    fn ended(&self, listing: &Listing, went: Option<&Target>) -> bool {
        let Some(list) = listing.room.put_out_list() else {
            return false;
        };
        let listed = &listing.listed;
        let hands = if listing.owes {
            list.take_owed()
        } else {
            list.ended(listed)
        };
        if !hands {
            return false;
        }
        let order = (list.model(), listed.pools());
        let (rooms, now) = (self.in_force(), Instant::now());
        if let (Some(went), Some(admitted)) = (went, rooms.spec.engine().admitted()) {
            admitted.restated_of(went, &self.clock, now);
        }
        if self.tickets.handed(&listing.room, order, &*rooms, now) {
            return false;
        }
        list.owe();
        true
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/put_out/tests.rs"]
mod tests;
