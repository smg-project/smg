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
//! runs none of this. Its own queue says how far a put-out reaches into
//! its requests (`preemptible`): a request of a queue that says `never`,
//! or says nothing, is listed nowhere.
//!
//! A request that an arrival puts out ahead of its first byte is put back:
//! its host's wait ends with a ticket, the first of the request's own
//! queue ([`InProcess::put_back`]). Its host stops the request at its
//! worker, waits for the ticket's turn and places the request again. Its
//! client hears nothing of it. A request that is put out behind its first
//! byte, which a queue's `always` alone allows, ends: its host's wait ends
//! with the refusal. A request that was put back is listed no more.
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
//!
//! A controller decides for hosts it cannot ask. Its deciding thread
//! consents in each one's place ([`consenting`]), and keeps the request that
//! the step left under the number of the request's lease
//! ([`take_offered`]). The lease is listed where its send is heard, and an
//! arrival that puts it out names it to the gateway that holds it
//! ([`Loaded::lease_said`]). That gateway's host decides: it puts the
//! request out where no byte of the answer went.

#[cfg(feature = "controller")]
use std::task::{Wake, Waker};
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

#[cfg(feature = "controller")]
use super::Loaded;
use super::{
    request::Ticket,
    tickets::{once_more, Back, PutBack, Rooms},
    unplaced::Unplaced,
    InProcess,
};
#[cfg(feature = "follower")]
use crate::engine::framework::admission::put_out::Mark;
#[cfg(feature = "controller")]
use crate::{
    engine::framework::admission::put_out::OfLease,
    store::GatewayId,
    tracking::lease::{ReleaseReason, TransportClass},
};
use crate::{
    engine::{
        decision::{ShedReason, Target, ADMISSION_PREEMPTED},
        decision_engine::HeldDecision,
        framework::admission::{
            put_out::{Carried, Listed},
            LoadLimits, Part,
        },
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
/// books, its band, and what its listing keeps for a put-back, the seed of
/// its placing call among it.
struct Offer {
    room: Arc<LoadLimits>,
    part: Part,
    pools: u8,
    band: i32,
    carried: Carried,
}

/// Leaves a request of `band` that `load_limits` passed for the entry that
/// the calling thread runs its placing call through: its part `part` stands
/// booked on the pools `pools`. `carried` is what its listing keeps for a
/// put-back: the seed of its placing call, how long it waited on a ticket
/// before this pass, and the count of held blocks that its first call
/// stated. Nothing is left where the thread runs no such call, where the
/// load limits keep no list, for a band that lies under no entry with the
/// right, or for one whose own entry lets none of its requests be put out.
/// The step calls it where a first ask fits, and a ticket where its
/// request takes the turn up.
///
/// A request that a stage places from inside the call leaves its own
/// offer too. The entry tells them apart by the seed.
pub(super) fn offer(load_limits: &LoadLimits, part: Part, pools: u8, band: i32, carried: Carried) {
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
        carried,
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
            own.find(|offer| Some(offer.carried.seed) == seed)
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

#[cfg(feature = "controller")]
thread_local! {
    /// The request that the admission step passed inside the decision that
    /// the calling thread made last in a host's place ([`consenting`]), until
    /// the thread files that decision's pick ([`take_offered`]).
    static UNFILED: Cell<Option<Offer>> = const { Cell::new(None) };
    /// The lease that the arrival of the calling thread's ask named to be
    /// put out, with the gateway that holds it ([`Names`]), until the file
    /// of tickets takes the two ([`take_named`]).
    static NAMED: Cell<Option<(GatewayId, u64)>> = const { Cell::new(None) };
}

/// Runs `decide`, one decision that a controller's deciding thread makes of
/// a gateway's frame, in the place of the request's host. A controller
/// hears no word of a host's wait. So its thread says the word for every
/// request, and the admission step leaves each one it passes ([`offer`]).
///
/// Where `files` names the seed of a decision that the thread files a
/// lease for, the request that the step left under that seed waits with
/// the thread for that filing ([`take_offered`]). It waits there under no
/// key: the thread files the decision's pick next. A request that a stage
/// placed from inside the decision left an offer of its own, which is let
/// go here. A decision that files nothing leaves none.
#[cfg(feature = "controller")]
pub(crate) fn consenting<T>(
    decide: impl FnOnce() -> T,
    files: impl FnOnce(&T) -> Option<u64>,
) -> T {
    let consent = Consenting::begun();
    let decided = decide();
    consent.decided(files(&decided));
    decided
}

/// The word of [`consenting`] in two halves, for a decision that its
/// caller writes in line: a decision handed over as a closure is called
/// out of line, and its answer is copied once more. The value is made
/// ahead of the decision ([`Self::begun`]) and ended behind it
/// ([`Self::decided`]). Dropped unended, where the decision unwinds, it
/// lets the decision's offers go.
#[cfg(feature = "controller")]
pub(crate) struct Consenting(Consent);

#[cfg(feature = "controller")]
impl Consenting {
    /// Says the word for the decision that the calling thread makes next.
    ///
    /// Out of line and cold: only a document whose admission may put a
    /// placed request out comes here.
    #[cold]
    #[inline(never)]
    pub(crate) fn begun() -> Self {
        Self(Consent::given())
    }

    /// Ends the word behind the decision. `files` is the seed of a
    /// decision that the thread files a lease for: the request that the
    /// step left under that seed waits with the thread for that filing
    /// ([`take_offered`]).
    #[cold]
    #[inline(never)]
    pub(crate) fn decided(self, files: Option<u64>) {
        let left = self.0.left(files);
        let stale = UNFILED.replace(left);
        debug_assert!(
            stale.is_none(),
            "a request waits unfiled with this thread at a put"
        );
    }
}

/// Takes the request that the calling thread's last decision in a host's
/// place left for its filing ([`consenting`]), once: none waits behind the
/// take. A controller's filing takes it for each booked pick under a
/// document that states the right, whether the store files the pick a
/// lease or refuses it. Its thread takes it too where it counts a frame's
/// fault. So no request outlasts its own frame with the thread.
#[cfg(feature = "controller")]
pub(crate) fn take_offered() -> Option<OfLease> {
    let Offer {
        room,
        part,
        pools,
        band,
        ..
    } = UNFILED.take()?;
    Some(OfLease::Offered {
        room,
        part,
        pools,
        band,
    })
}

/// What an arrival wakes where it names a lease that a controller listed:
/// the lease's number, and the gateway that holds it. No host waits on
/// such an entry. The wake leaves the two with the arrival's thread. That
/// thread takes the file of tickets again behind its look, and the file
/// lists the lease for the gateway's session ([`take_named`]).
#[cfg(feature = "controller")]
struct Names {
    gateway: GatewayId,
    lease: u64,
}

#[cfg(feature = "controller")]
impl Wake for Names {
    fn wake(self: Arc<Self>) {
        NAMED.set(Some((self.gateway, self.lease)));
    }
}

/// Takes the lease that the calling thread's ask named to be put out, with
/// the gateway that holds it ([`Names`]), once.
#[cfg(feature = "controller")]
pub(super) fn take_named() -> Option<(GatewayId, u64)> {
    NAMED.take()
}

/// Whether a lease that ends by `said` ended as its gateway's host gives a
/// request up ahead of the first byte of its answer: a release as
/// abandoned, or an end of the class cancelled with no time to a first
/// token. The contract states no word of its own for a request that was
/// put out. Any other end is no put-out, whether or not a byte went: a
/// failed connect reads so, and so does a release as expired.
///
/// The teller of a pair's words reads the same test of the decode's end:
/// any other completion of that side ends the pair's listing.
#[cfg(feature = "controller")]
pub(crate) fn sent_no_byte(said: &Said) -> bool {
    match said {
        Said::Released(_, reason) => matches!(reason, ReleaseReason::Abandoned),
        Said::Completed(outcome) => {
            outcome.class == TransportClass::Cancelled && outcome.ttft_micros == 0
        }
        Said::Dispatched(..) => false,
    }
}

#[cfg(feature = "controller")]
impl Loaded<'_, '_> {
    /// A word of the lease `lease`, which `gateway` holds, under a document
    /// whose admissions may put a placed request out: what a controller
    /// keeps of the lease for an arrival moves with it ([`OfLease`]). The
    /// word is read behind its telling: the telling ended the lease's
    /// booking, and the counts heard the end of a send.
    ///
    /// - **Its send.** The lease is listed from here, as the newest of its
    ///   band: an arrival puts out the request whose send it heard last.
    ///   A send said again leaves the lease listed as it stands.
    /// - **Its end or its release.** A lease that no arrival named leaves
    ///   the list. One that was named and ended as a host gives a request
    ///   up ahead of its first byte was put out ([`sent_no_byte`]): it is
    ///   counted so, by its band and the arrival's, and its room goes to
    ///   its order of tickets, in that call
    ///   ([`Tickets::handed`](super::tickets::Tickets::handed)). A named
    ///   lease that ends any other way counts as a lost try. Mostly a byte
    ///   went first, and nobody was put out. A gateway may refuse a request
    ///   just as its worker's answer ends: that request was put out, and
    ///   its lease counts as a lost try.
    ///
    /// The end of a send moves no load limit's use: a request that was
    /// sent stands in its workers' parts until they are restated. So the
    /// workers that `went` states are restated first, and the order is
    /// judged by sums that read the request no more, as at the end of a
    /// request that a host's own engine listed. `went` states the workers
    /// that the lease's sides stood on, as its file read them ahead of the
    /// word: it is called for a lease that was put out, and for no other.
    /// Nothing is booked in the place of another part: the ticket's one
    /// booking is tried against every sum, as any booking is. A room that
    /// no ticket takes here is owed, and the upkeep's next pass hands it
    /// on.
    ///
    /// The word comes here under a turn of the leases' files. Under it this
    /// call takes the restates' lock and lets it go, and then the lock of
    /// the file of tickets. No holder of either waits for a turn of the
    /// leases' files.
    ///
    /// A pair's lease, and an encode request's, is one request's under one
    /// number: listed once, by the part it books on both its pools. Its
    /// teller says a send of either side, and two ends: a completion of
    /// the decode that is no giving-up, and the pair's last word. A word
    /// of one side beside a side in flight is not said here. A host's own
    /// engine ends a pair's listing at the first end of either side, and
    /// offers a room that stands owed again at the pair's next word: a
    /// pair's guard lends no state of its sides. A controller's file reads
    /// both sides, so a pair's room goes on once, at its last word.
    ///
    /// A lease that a new leader learns from a gateway's hello was offered
    /// to no list there: its send lists nothing, and nobody names it.
    ///
    /// The document in force is asked, as for a lease's booking: a lease
    /// of an earlier document keeps nothing there. Out of line and cold:
    /// a lease whose request booked nothing never comes here.
    #[cold]
    #[inline(never)]
    pub(crate) fn lease_said(
        self,
        (gateway, lease): (GatewayId, u64),
        said: &Said,
        went: impl FnOnce() -> Target,
    ) {
        let Some(admitted) = self.document.spec.engine().admitted() else {
            return;
        };
        let Some(kept) = admitted.take_out(lease) else {
            return;
        };
        match (kept, said) {
            (
                OfLease::Offered {
                    room,
                    part,
                    pools,
                    band,
                },
                Said::Dispatched(..),
            ) => {
                let waker = Waker::from(Arc::new(Names { gateway, lease }));
                let list = room.put_out_list();
                let listed = list.and_then(|list| list.list_named(part, pools, band, waker));
                if let Some(listed) = listed {
                    admitted.keep_out(lease, OfLease::Listed { room, listed });
                }
            }
            // An end ahead of the send: the request stood on no list.
            (OfLease::Offered { .. }, _) => {}
            (kept @ OfLease::Listed { .. }, Said::Dispatched(..)) => {
                admitted.keep_out(lease, kept);
            }
            (OfLease::Listed { room, listed }, _) => {
                let Some(list) = room.put_out_list() else {
                    return;
                };
                if !list.ended(&listed) {
                    return;
                }
                let tickets = &self.object.tickets;
                if !sent_no_byte(said) {
                    tickets.tries.lost();
                    return;
                }
                tickets.tries.put_out();
                if let Some(by) = listed.named_by() {
                    room.count_put_out(listed.band(), by);
                }
                // The request's own workers are restated first: the sums
                // then read its ended sends no more.
                let now = Instant::now();
                admitted.restated_of(&went(), &self.object.clock, now);
                let order = (list.model(), listed.pools());
                if !tickets.handed(&room, order, self.document, now) {
                    // No ticket took the room in this call: the upkeep
                    // hands it on.
                    list.owe();
                }
            }
        }
    }
}

/// A placed request that an arrival may put out, as its host holds it.
///
/// The host keeps the value beside the request. It tells the engine the
/// first byte of the answer ([`Self::first_byte`]), and waits for the
/// request being put out ([`Self::preempted`]). Until the first byte the
/// engine reads the request as one that sent none.
///
/// The request's own queue says how far a put-out reaches (`preemptible`).
/// Under `before_first_byte` the request leaves the list at its first
/// byte. Under `always` it stays listed behind that byte, for as long as
/// its host keeps this value and its placement stands.
///
/// The request leaves the list where its placement ends, whatever its host
/// does with this value: dropping the value takes it off the list too.
/// Where the request was put out, the end of its placement hands its room
/// to the tickets that wait, in that call. A host may let the value go
/// ahead of that end or behind it.
///
/// A request that was put out ahead of its first byte is put back: the
/// wait ends with a ticket ([`Unplaced::Held`]), which stands first in the
/// request's own queue. The ticket is the wait's until its host takes the
/// ticket's turn ([`InProcess::turn`]). A value dropped while the ticket
/// still waits and no host took its turn gives the ticket up, so a host
/// that reads no ticket off the wait leaves none on file. So the order is
/// the host's to keep: it takes the turn first, and lets this value go
/// behind that call. A request whose ticket was given up asks as a new
/// arrival where its host places it again.
///
/// A request that its controller's answer placed stands on no list of
/// this engine: its controller lists the request's lease, and names that
/// lease to its host's link where it puts the request out. The value is
/// the same to its host. Dropping it hands nothing on here: the room is
/// its controller's, which hands it on at the lease's end. Such a request
/// is put out ahead of its first byte alone, and is not put back: its
/// wait ends with the refusal.
#[must_use = "dropping the wait takes the request off the list of those an arrival may put out"]
pub struct Preemptible {
    held: Held,
}

/// What a wait ends with where its request is put out and not put back:
/// the refusal under [`ADMISSION_PREEMPTED`], with a retry hint of one
/// second.
const PREEMPTED: Unplaced = Unplaced::Shed {
    reason: ShedReason::Saturated,
    emptied_by: ADMISSION_PREEMPTED,
    retry_after_secs: 1,
    side: None,
};

/// What a wait stands on: who may put its request out.
enum Held {
    /// A request that an admission of this engine listed: an arrival of
    /// this engine puts it out. The engine keeps the listing under the
    /// number of the request's lease, `lease`.
    Listed {
        engine: &'static InProcess,
        room: Arc<LoadLimits>,
        listed: Arc<Listed>,
        lease: u64,
    },
    /// A request that its controller's answer placed. The host's link
    /// keeps the mark beside the request's lease, and the frame by which
    /// the controller names that lease takes it.
    #[cfg(feature = "follower")]
    Named(Arc<Mark>),
}

impl fmt::Debug for Preemptible {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut shown = f.debug_struct("Preemptible");
        match &self.held {
            Held::Listed { listed, .. } => shown.field("listed", listed),
            #[cfg(feature = "follower")]
            Held::Named(mark) => shown.field("named", mark),
        };
        shown.finish_non_exhaustive()
    }
}

impl Preemptible {
    /// The first byte of the request's answer is about to go: `true` where
    /// it may go. `false` where an arrival put the request out first: its
    /// host sends no byte, and goes on by what [`Self::preempted`] ends
    /// with, which then ends at once.
    ///
    /// Behind a `true` no arrival puts the request out, but under a queue
    /// that says `always`: there the request stays listed, and an arrival
    /// may still put it out, to end ([`Self::preempted`]).
    ///
    /// One compare-and-swap against the engine's own decides, so exactly
    /// one of the two wins. A host that asks again reads the same answer,
    /// and so does one that asks behind the end of the placement. For a
    /// request that its controller placed, the other side is the frame by
    /// which that controller names the request's lease.
    #[must_use]
    pub fn first_byte(&self) -> bool {
        match &self.held {
            Held::Listed { room, listed, .. } => {
                let list = room.put_out_list();
                list.is_none_or(|list| list.first_byte(listed))
            }
            #[cfg(feature = "follower")]
            Held::Named(mark) => mark.first_byte(),
        }
    }

    /// Ends where an arrival puts the request out, with what its host goes
    /// on by. Either way the host ends its call to the worker, as it ends
    /// any request it gives up, and ends the placement.
    ///
    /// - **Put back** ([`Unplaced::Held`]): the request was put out ahead
    ///   of its first byte, and its client received nothing. The ticket
    ///   stands first in the request's own queue, with the wait that its
    ///   first ticket left it. The host takes the ticket's turn
    ///   ([`InProcess::turn`]) and places the request again with it
    ///   ([`PlaceRequest::ticket`](super::request::PlaceRequest::ticket)),
    ///   as it does for any held request. It takes the turn while it still
    ///   keeps this wait: a wait dropped ahead of that call gives the
    ///   ticket up. The client waits on, and hears nothing of it. A
    ///   request that was put back is listed no more.
    /// - **Ended**: the refusal of the kind
    ///   [`Refusal::Preempted`](super::unplaced::Refusal::Preempted),
    ///   under a retry hint of one second. A request that was put out
    ///   behind its first byte ends so, under a queue that says `always`
    ///   and where its host kept this wait behind that byte: its host ends
    ///   the stream with an error. So does a request that
    ///   its controller's answer placed, ahead of its first byte. So does
    ///   one whose ticket the engine could not file: the admission step is
    ///   closed, or its admission holds 65535 tickets.
    ///
    /// Every ask reads the same answer: the ticket is filed once.
    ///
    /// It never ends for a request that nobody put out. Under
    /// `before_first_byte` that is every request whose first byte went.
    /// Its host selects it beside the request's own work.
    pub async fn preempted(&self) -> Unplaced {
        let put_out = poll_fn(|cx| match &self.held {
            Held::Listed { listed, .. } => listed.poll_put_out(cx),
            #[cfg(feature = "follower")]
            Held::Named(mark) => mark.poll_put_out(cx),
        });
        put_out.await;
        match &self.held {
            Held::Listed {
                engine,
                room,
                listed,
                ..
            } if listed.sent_none() => engine.put_back(room, listed),
            Held::Listed { .. } => PREEMPTED,
            #[cfg(feature = "follower")]
            Held::Named(_) => PREEMPTED,
        }
    }
}

impl Drop for Preemptible {
    fn drop(&mut self) {
        match &self.held {
            Held::Listed {
                engine,
                room,
                listed,
                lease,
            } => {
                // The ticket of a put-back whose turn no host took: it
                // leaves the file here, with the booking of a turn that
                // came unread.
                if let Some(id) = listed.backed() {
                    engine.untaken(id);
                }
                let Some(list) = room.put_out_list() else {
                    return;
                };
                // A request that an arrival put out keeps its listing with
                // the engine: the end of its placement hands its room on.
                // Any other leaves the list here, and the engine keeps it
                // no longer: a room that stands owed behind that end is
                // the upkeep's from here.
                if !list.let_go(listed) {
                    drop(engine.listings.take(*lease));
                }
            }
            // The room of a request that its controller placed is that
            // controller's: it hands the room on where the lease it named
            // ends. A frame that names the lease behind this drop finds
            // the mark ended, and tells nothing.
            #[cfg(feature = "follower")]
            Held::Named(mark) => {
                mark.ended();
            }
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
    /// put one placed request of a lower queue out (`can_preempt`), as far
    /// as that queue's own word reaches (`preemptible`). Calling through
    /// this entry is the host's consent: a request placed by any other
    /// call is never put out.
    ///
    /// The wait is `None` for a request that the call did not place, and
    /// for one that nobody may put out: no admission of the spec in force
    /// holds its band, its admission's entries state no such right, no
    /// entry with the right lies over its band, its own queue says `never`
    /// or says nothing, or no part of it stands booked. It is `None` too
    /// for a request that was put back, at the call that takes its
    /// ticket's turn up: nobody puts that request out again. A host that
    /// reads `None` owes no word of the request's first byte.
    ///
    /// A request that the call placed by its controller's answer is
    /// handed a wait too, under a spec that states the right: its
    /// controller lists the request's lease, and names that lease to the
    /// host's link where an arrival of the fleet puts the request out
    /// (the wire's `Preempt`). Such a wait is handed out whatever band the
    /// request is of: its controller knows who may be put out.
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
    #[inline]
    pub fn preemptible<'a>(
        &'static self,
        placing: impl FnOnce() -> Result<Placement<'a>, Unplaced>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<Preemptible>) {
        if !self.can_preempt() {
            return (placing(), None);
        }
        // The placing call stands in line between the word and the listing:
        // the listing reads its answer in the place the call wrote it to.
        let consent = Consent::given();
        let placed = placing();
        let wait = self.listed(consent, &placed);
        (placed, wait)
    }

    /// The listing behind the placing call of [`Self::preemptible`], under
    /// a spec that states the right: ends the word `consent` of that call,
    /// and lists the request that the call placed, as `placed` says it.
    /// Out of line, and written once for every host's call: the entry in
    /// its caller is the one load, the word, the call and this.
    #[inline(never)]
    fn listed(
        &'static self,
        consent: Consent,
        placed: &Result<Placement<'_>, Unplaced>,
    ) -> Option<Preemptible> {
        // The call's own request by its seed, and the lease it holds. A
        // request that the call did not place, or placed under no lease, is
        // listed nowhere: a listing ends at its lease's last word.
        let own = placed.as_ref().ok().and_then(Placement::seed_and_lease);
        let left = consent.left(own.map(|(seed, _)| seed));
        let wait = left.zip(own).and_then(|(offer, (_, lease))| {
            let list = offer.room.put_out_list()?;
            let listed = list.list(offer.part, offer.pools, offer.band, offer.carried)?;
            // No lease's number is given twice: a listing that stood under
            // this one is of a lease that ended with no word.
            if let Some(before) = self.listings.keep(lease, &offer.room, &listed) {
                self.ended(&before, None);
            }
            let held = Held::Listed {
                engine: self,
                room: offer.room,
                listed,
                lease,
            };
            Some(Preemptible { held })
        });
        // A request that its controller's answer placed passed no step
        // of this engine, so the step left nothing. Its controller lists
        // the request's lease, and the host's link keeps the wait's mark
        // beside that lease: the placement is asked for it behind the
        // call, so the placing itself reads no word of this.
        #[cfg(feature = "follower")]
        let wait = wait.or_else(|| {
            let named = placed.as_ref().ok()?.waits_put_out()?;
            let held = Held::Named(named);
            Some(Preemptible { held })
        });
        wait
    }

    /// What the wait of `listed` ends with, where an arrival put the
    /// request out ahead of its first byte: the ticket of its put-back
    /// ([`Unplaced::Held`]). `room` is the load limits that listed the
    /// request.
    ///
    /// The ticket is filed at the first ask, and every later ask reads
    /// that one ([`Listed::back`]). It is filed under the document in
    /// force now, which may be a later one than placed the request
    /// ([`Tickets::put_back`](super::tickets::Tickets::put_back)). A push
    /// between this call's read of the document and the file's lock lends
    /// the file an earlier document: the call then asks once more, under
    /// the document in force.
    ///
    /// Where no ticket is filed the wait ends with the refusal
    /// ([`PREEMPTED`]): the step is closed, the admission holds as many
    /// tickets as a file counts, or a second push met the second ask.
    ///
    /// Out of line and cold: only a request that was put out comes here.
    #[cold]
    #[inline(never)]
    fn put_back(&self, room: &LoadLimits, listed: &Listed) -> Unplaced {
        let filed = listed.back(|| {
            let model = room.put_out_list()?.model();
            let (band, pools) = (listed.band(), listed.pools());
            let ask = || {
                let (rooms, now) = (self.in_force(), Instant::now());
                // The load limits that the document in force lends for the
                // request, read here as what they are: the file's ask reads
                // one kind of room for every filing.
                let lent = Rooms::room(&*rooms, room.name(), model, pools);
                let lent = lent.filter(|lent| lent.holds(band));
                let back = PutBack {
                    room,
                    lent: lent.as_deref(),
                    model,
                    band,
                    part: listed.part(),
                    pools,
                    carried: listed.carried(),
                };
                self.tickets.put_back(&back, &*rooms, now)
            };
            let answer = match ask() {
                Back::Earlier => ask(),
                answer => answer,
            };
            match answer {
                Back::Filed {
                    id,
                    max_wait_micros,
                } => Some((id, max_wait_micros)),
                Back::Refused | Back::Earlier => None,
            }
        });
        filed.map_or(PREEMPTED, |(id, max_wait_micros)| {
            Unplaced::Held(Ticket {
                id,
                max_wait_micros,
            })
        })
    }

    /// The wait of a request that was put back is let go: the ticket of
    /// number `id`, which its put-back filed, is given up where no host
    /// took its turn, with the booking of a turn that came unread
    /// ([`Tickets::give_up_untaken`](super::tickets::Tickets::give_up_untaken)).
    ///
    /// A push between this call's read of the document and the file's lock
    /// lends the file an earlier document. The call then asks once more,
    /// under the document in force.
    #[cold]
    #[inline(never)]
    fn untaken(&self, id: u64) {
        let now = Instant::now();
        once_more(|| self.tickets.give_up_untaken(id, &*self.in_force(), now));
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
