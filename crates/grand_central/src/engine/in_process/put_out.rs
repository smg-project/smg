//! A host's side of a request that an arrival may put out (`can_preempt`):
//! the placing call that takes the wait ([`InProcess::preemptible`]), the
//! wait ([`Preemptible`]), and what the engine keeps of a listed request
//! until its placement ends ([`Listings`]).
//!
//! An admission whose queues state the right keeps a list of the requests
//! it placed ([`List`]).
//! A request is listed only where its host takes the wait: a host that never
//! does has no request put out. The admission step hands nothing back beside
//! its answer, so the calling thread carries the consent across the placing
//! call: the step leaves each request it passed under its own seed
//! ([`offer`]), and the entry lists only the request whose seed is the
//! call's. A request a stage places inside the call is another call's.
//!
//! A queue says how far a put-out reaches into its own requests (`preemptible`): a request of
//! a queue that says `never`, or nothing, is listed nowhere.
//!
//! A request put out ahead of its first byte is put back: its host's wait ends with a ticket,
//! first among the waiting requests of its queue ([`InProcess::put_back`]). Its host stops the
//! request at its worker, waits for the turn and places it again; its client hears nothing. A
//! request put out behind its first byte, which a queue's `always` alone allows, ends with the
//! refusal. A request that was put back is listed no more.
//!
//! A listing ends where its request's placement ends, whatever its host does
//! with the wait. The engine keeps each listing by its request's lease
//! number, and the lease's last word ends it. Where an arrival put the
//! request out, that word hands the request's room on, once.
//!
//! A controller decides for hosts it cannot ask: its deciding thread
//! consents in each one's place ([`consenting`]) and keeps the request the
//! step left for the request's lease ([`take_offered`]). The lease is listed
//! where its send is heard, and an arrival that puts it out names it to the
//! gateway that holds it ([`Loaded::lease_said`]). That gateway's host puts
//! the request out where no byte of the answer went.

#[cfg(feature = "controller")]
use std::task::{Wake, Waker};
use std::{
    any::Any,
    cell::{Cell, RefCell},
    fmt,
    future::poll_fn,
    ptr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smg_worker::identity::basic::GuardKept;

#[cfg(feature = "controller")]
use super::Loaded;
use super::{
    request::Ticket,
    tickets::{until_taken, Back, PutBack, Rooms},
    unplaced::Unplaced,
    InProcess,
};
#[cfg(feature = "follower")]
use crate::engine::framework::admission::put_out::Mark;
#[cfg(feature = "controller")]
use crate::{
    engine::framework::admission::put_out::OfLease,
    store::GatewayId,
    tracking::lease::{Dispatch, ReleaseReason},
};
use crate::{
    engine::{
        decision::{ShedReason, Target, ADMISSION_PREEMPTED},
        decision_engine::{DecideOutcome, HeldDecision},
        framework::admission::{
            put_out::{Carried, Handoff, List, Listed},
            suppress_in_flight_decrement, Admitted, LoadLimits, Part,
        },
        lease_events,
        view::WorkerId,
    },
    tracking::{
        lease::{Said, Side, TransportClass},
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
/// the calling thread runs its placing call through: its `part` stands
/// booked on `pools`. `carried` is what its listing keeps for a put-back: the placing call's
/// seed, how long it waited on a ticket, and the held blocks its first call stated. Nothing is
/// left where the thread runs no such call, the load limits keep no list, no entry with the
/// right lies over `band`, or the band's own entry lets none of its requests be put out. A
/// request that a stage places from inside the call leaves its own offer; the entry tells them
/// apart by seed.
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

/// The consent of a host that takes the wait, while its placing call runs.
/// It saves the thread's state at the call's start, so a nested call keeps
/// the outer call's consent and offers apart; both are restored on drop, at
/// the call's end and where it unwinds.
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
    /// Whether an earlier word of the lease left its room owed: each side's
    /// end of a given-up pair offers the room again ([`InProcess::lease_said`]).
    owes: bool,
}

/// What the engine keeps of the requests it listed, by the number of each
/// one's lease. A listing ends where its request's placement ends,
/// whatever its host does with the wait: a host may keep the wait past the
/// placement, and no arrival puts out a request whose placement is gone.
///
/// [`InProcess::preemptible`] keeps a listing here. The lease's last word
/// takes it out ([`InProcess::lease_said`]), and so does the wait's drop
/// where nobody put the request out.
#[derive(Debug, Default)]
pub(super) struct Listings {
    /// How many listings stand. A lease's word reads it ahead of any lock:
    /// an engine that lists nothing takes none.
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

    /// Marks the listing of `lease`, where one stands, as dispatched on `side`
    /// ahead of recording its dispatch credit.
    pub(super) fn mark_sent(&self, lease: u64, side: Side) {
        if self.kept.load(Ordering::Relaxed) == 0 {
            return;
        }
        let Some(shard) = self.of(lease) else {
            return;
        };
        if let Some(listing) = shard.lock().get(&lease) {
            listing.listed.mark_sent(side);
        }
    }

    /// Records a live `WorkerLoadGuard` on the listed single request of
    /// `lease` when its room reads `sent.in_flight`, returning the listing and
    /// room so the guard can decrement the count ahead of load release and
    /// restate or hand off on drop.
    pub(super) fn guard_added(&self, lease: u64) -> Option<(Arc<LoadLimits>, Arc<Listed>)> {
        if self.kept.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let shard = self.of(lease)?;
        let shard = shard.lock();
        let listing = shard.get(&lease)?;
        if !listing.room.reads_in_flight() {
            return None;
        }
        listing.listed.guard_added();
        Some((Arc::clone(&listing.room), Arc::clone(&listing.listed)))
    }

    /// The listing of `lease`, where one stands, was sent on `side`: `tokens` states the
    /// send's tokens and what its worker holds of them ([`LoadLimits::sent_listed`]).
    fn counted(&self, lease: u64, side: Side, tokens: impl FnOnce() -> (u32, u32)) {
        if self.kept.load(Ordering::Relaxed) == 0 {
            return;
        }
        let Some(shard) = self.of(lease) else {
            return;
        };
        if let Some(listing) = shard.lock().get(&lease) {
            listing
                .room
                .sent_listed(&listing.listed, side, Some(tokens()));
        }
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
    /// The request the step passed in the thread's last decision in a host's
    /// place ([`consenting`]), until the thread files its pick ([`take_offered`]).
    static UNFILED: Cell<Option<Offer>> = const { Cell::new(None) };
    /// The lease the arrival of the thread's ask named to be put out, with its
    /// gateway ([`Names`]), until the file of tickets takes both ([`take_named`]).
    static NAMED: Cell<Option<(GatewayId, u64)>> = const { Cell::new(None) };
}

/// Runs `decide`, one decision a controller's deciding thread makes of a
/// gateway's frame, consenting in the place of the request's host, whose
/// wait a controller cannot hear. The step leaves each request it passes
/// ([`offer`]). Where `files` names the seed of a decision the thread files a
/// lease for, that seed's request waits with the thread for the filing, which
/// comes next ([`take_offered`]). Every other offer, a stage's included, is let go.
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

/// [`consenting`] in two halves, for a decision its caller writes in line (a
/// closure is called out of line, and its answer copied once more): made
/// before the decision ([`Self::begun`]) and ended after it ([`Self::decided`]).
/// Dropped unended, where the decision unwinds, it lets the decision's offers go.
#[cfg(feature = "controller")]
pub(crate) struct Consenting(Consent);

#[cfg(feature = "controller")]
impl Consenting {
    /// Consents for the decision the calling thread makes next. Cold: only a
    /// spec whose admission may put a placed request out comes here.
    #[cold]
    #[inline(never)]
    pub(crate) fn begun() -> Self {
        Self(Consent::given())
    }

    /// Ends the consent after the decision: the request the step left under
    /// the seed `files` waits with the thread for its filing ([`take_offered`]).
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

/// Takes, once, the request the thread's last decision in a host's place
/// left for its filing ([`consenting`]). A controller's filing takes it for
/// each booked pick under a spec that states the right, whether the store
/// files the pick a lease or refuses it, and the thread takes it where it
/// counts a frame's fault: no request outlasts its own frame with the thread.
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
        ended: None,
    })
}

/// What an arrival wakes where it names a lease a controller listed: the
/// lease's number and the gateway that holds it. No host waits on it; the
/// wake leaves the two with the arrival's thread, whose file of tickets then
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
/// request up before the first byte of its answer: a release as abandoned,
/// or a cancelled end with no time to a first token. The contract has no
/// word of its own for a put-out request. Any other end is no put-out,
/// whether or not a byte went (a failed connect, a release as expired). A
/// pair's teller reads the same test of the decode's end: any other
/// completion of that side ends the pair's listing.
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
    /// A controller lists a lease once, on its first dispatch. Every dispatch
    /// updates the listing's credit for the side that sent. On a named
    /// lease, an end before the first byte counts as an eviction. Otherwise
    /// the attempt is lost. Restate the evicted lease's workers before
    /// offering the order a turn. An unused turn is owed at the next sweep.
    ///
    /// # Invariants
    /// - Called after the word's telling: the lease's booking has ended and
    ///   the counts heard the end of the send.
    /// - Called under a turn of the leases' files; takes the restates' lock, lets it go,
    ///   then the tickets' lock. No holder of either waits for a turn of the leases' files.
    /// - A pair's or an encode request's lease is listed once, by the part it
    ///   books on both pools; its room goes on once, at its last word.
    #[cold]
    #[inline(never)]
    pub(crate) fn lease_said(
        self,
        (gateway, lease): (GatewayId, u64),
        said: &Said,
        went: impl FnOnce() -> Target,
        sent: impl FnOnce(Dispatch) -> (Side, Option<(u32, u32)>),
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
                    ended,
                },
                Said::Dispatched(dispatch, _),
            ) => {
                let waker = Waker::from(Arc::new(Names { gateway, lease }));
                let placed = went();
                let first = |listed: &Listed| {
                    if let Some(ended) = ended {
                        room.sent_listed(listed, ended, None);
                    }
                    let (side, held) = sent(*dispatch);
                    room.sent_listed(listed, side, held);
                };
                let listed = admitted.list_named(&room, (part, pools, band), &placed, waker, first);
                if let Some(listed) = listed {
                    admitted.keep_out(lease, OfLease::Listed { room, listed });
                }
            }
            // An end ahead of the send: the request stood on no list.
            (OfLease::Offered { .. }, _) => {}
            (OfLease::Listed { room, listed }, Said::Dispatched(dispatch, _)) => {
                let (side, counted) = sent(*dispatch);
                room.sent_listed(&listed, side, counted);
                admitted.keep_out(lease, OfLease::Listed { room, listed });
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
                // The request's own workers are restated first: their loads
                // then read its ended sends no more.
                let now = Instant::now();
                let reopened = admitted.restated_of(&went(), &self.object.clock, now);
                let order = (list.model(), listed.pools());
                let (taken, deferred) = tickets.handed(&room, order, self.document, now);
                if !taken {
                    // No ticket took the room in this call: the upkeep
                    // hands it on.
                    list.owe();
                }
                tickets.seek_deferred(deferred, now);
                if reopened {
                    tickets.reported(self.document, now);
                }
            }
        }
    }
}

/// A placed request that an arrival may put out, as its host holds it. Until
/// the host calls [`Self::first_byte`] or [`Self::commit`] the engine reads the
/// request as one that sent none; the host waits for the put-out with
/// [`Self::preempted`]. The request leaves the list where its placement ends
/// or the value drops; a put-out one's placement end hands its room to the
/// waiting tickets in that call, whenever the value drops. A request its
/// controller placed stands on no list of this engine, and dropping its value
/// hands nothing on here: its controller hands the room on at the lease's end.
///
/// The request's own queue says how far a put-out reaches (`preemptible`).
/// Under `before_first_byte` the request leaves the list at its first
/// byte. Under `always` it stays listed behind that byte until its host
/// commits, drops this value or ends the placement.
///
/// A request that was put out ahead of its first byte is put back: the
/// wait ends with a ticket ([`Unplaced::Held`]), which stands first among
/// the waiting requests of its queue. The ticket is
/// the wait's until its host takes the ticket's turn
/// ([`InProcess::turn`]). A value dropped while the ticket still waits and
/// no host took its turn gives the ticket up, so a host that reads no
/// ticket off the wait leaves none on file. So the order is the host's to
/// keep: it takes the turn first, and lets this value go behind that
/// call. A request whose ticket was given up asks as a new arrival where
/// its host places it again.
///
/// A request that is put back is trued up once by its limits, whichever
/// comes first of two words. Where the ticket of its put-back is filed
/// first, the request keeps its charge: the word that ends the placement
/// of the run that was put out trues nothing up, a good end too, and the
/// end of the second run does. Where a good end of that run is told first
/// and states a count, it trues a single request's charge up as any end:
/// a host may keep an answer that ended in the instant of the put-out,
/// and let this value go unasked. A ticket that is filed behind such an
/// end takes no word of a charge at its turn, and the second run's end
/// settles nothing: the request is charged what one run used, in either
/// order. A good end that states no count settles as any such end, which
/// moves nothing, and leaves the charge to a second run: the ticket that
/// is filed behind it keeps the part that was charged as cached. A wait
/// that files no ticket leaves the charge to the end of the run that was
/// put out. A request that no limit of tokens charged keeps no charge,
/// and no word of one is said for it. A pair's charge ends untrued at
/// the first word that ends a side of it, whatever that word says: a pair
/// that runs again is trued up by its second run, and one whose host
/// keeps its answer stays charged the size it stated.
///
/// A request its controller placed is put out ahead of its first byte alone, and is not put
/// back: its wait ends with the refusal.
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
    /// A request an admission of this engine listed, for an arrival of this
    /// engine to put out; the engine keeps the listing under `lease`.
    Listed {
        engine: &'static InProcess,
        room: Arc<LoadLimits>,
        listed: Arc<Listed>,
        lease: u64,
    },
    /// A request its controller's answer placed: the host's link keeps the mark
    /// by the lease, and the controller's frame that names the lease takes it.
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
    /// Whether the first response byte may go. If eviction won, send no
    /// byte and read [`Self::preempted`], which is ready. Asking again gives
    /// the same answer, even after the placement ends.
    ///
    /// Under `always` keep watching for eviction after sending the byte.
    /// To stop watching at the first byte, call [`Self::commit`] instead.
    /// A controller can evict only before the first byte.
    #[must_use]
    pub fn first_byte(&self) -> bool {
        self.may_send(List::first_byte)
    }

    /// Stop accepting eviction before sending a byte or doing irreversible
    /// work. Even under `always`, `true` rules out any later eviction.
    /// If eviction won, this returns `false` and [`Self::preempted`] is ready.
    #[must_use]
    pub fn commit(&self) -> bool {
        self.may_send(List::commit)
    }

    fn may_send(&self, local: impl FnOnce(&List, &Listed) -> bool) -> bool {
        match &self.held {
            Held::Listed { room, listed, .. } => {
                let list = room.put_out_list();
                list.is_none_or(|list| local(list, listed))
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
    ///   stands first among the waiting requests of its queue, with the
    ///   wait that its first ticket left it. The host
    ///   takes the ticket's turn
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
                // A put-out request keeps its listing: its placement's end
                // hands its room on. Any other leaves the list and the engine
                // here; a room owed after that end is the upkeep's.
                if !list.let_go(listed) {
                    drop(engine.listings.take(*lease));
                }
            }
            // The room is the controller's, handed on where the lease it
            // named ends. A frame that names the lease after this drop finds
            // the mark ended and tells nothing.
            #[cfg(feature = "follower")]
            Held::Named(mark) => {
                mark.ended();
            }
        }
    }
}

/// Whether the last word of the run that was put out ends the charge of a
/// single request untrued ([`InProcess::lease_said`]). `listed` stands put
/// out ahead of its first byte, and `admitted` keeps the words of the
/// charges. A release and an end that failed end the charge untrued, as
/// under any request. A good end settles as any end where the request
/// keeps no word of a charge, since no limit of tokens charged it: the
/// listing then says no word, and a ticket of its put-back states the
/// document that listed the request, as any ticket. Its turn takes the
/// word made again, as any ticket's does: that word names every limit of
/// tokens that can read the request, also one that does not enforce and
/// had no room for it
/// ([`Charged::again`](crate::engine::framework::limits::Charged::again)).
///
/// A good end of a request that keeps a charge is one of the two words
/// that the listing decides between, with the filing of the put-back's
/// ticket. Where it states a count it trues the charge up, but where the
/// ticket was filed first ([`Listed::trues`]). Where it states none it
/// settles as any such end, which moves nothing, and a ticket filed behind
/// it keeps the part that was charged as cached ([`Listed::uncounted`]).
/// So a host that keeps such an answer sees its estimate stand as it was
/// charged. Where the ticket was filed first, the end ends the charge
/// untrued, and that part moves to the uncached budget.
///
/// Out of line and cold: only a request that was put out comes here.
#[cold]
#[inline(never)]
fn ends_untrued(admitted: &Admitted, held: &HeldDecision<'_>, said: Said, listed: &Listed) -> bool {
    let Said::Completed(outcome) = said else {
        return true;
    };
    if outcome.class != TransportClass::Ok {
        return true;
    }
    let Some(cached) = admitted.kept_cached(held) else {
        return false;
    };
    if outcome.tokens_in == 0 && outcome.tokens_out == 0 {
        return !listed.uncounted(cached);
    }
    !listed.trues()
}

impl InProcess {
    /// Runs `placing`, one placing call of this engine on the calling thread, for a host that takes
    /// the wait for its request being put out: the call's answer, and that wait where the engine
    /// listed the request. Calling through here is the host's consent: a request placed by any
    /// other call is never put out. `placing` must make its call on the thread that runs it. The
    /// wait is `None` for a request the call did not place, and where no admission in force holds
    /// its band, no entry with the right lies over its band, its own queue says `never`, or no part of
    /// it stands booked. It is `None` too for a put-back, at the call that takes its ticket's
    /// turn up: nobody puts that request out again. A host that reads `None` owes no word of
    /// the first byte. A request its controller's answer placed
    /// gets a wait whatever its band, under a spec stating the right. Under no such spec this is
    /// the plain call behind one load ([`Self::can_preempt`]), but handing the answer back beside
    /// the wait still costs some fifty instructions a request (Callgrind): a host that asks
    /// [`Self::can_preempt`] first and makes the plain call on `false` pays the load alone.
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

    /// The listing behind [`Self::preemptible`]'s placing call: ends its
    /// `consent` and lists the request it placed, as `placed` says it. Out of
    /// line, so the entry inlined in each caller is the load, the consent,
    /// the call and this.
    #[inline(never)]
    fn listed(
        &'static self,
        consent: Consent,
        placed: &Result<Placement<'_>, Unplaced>,
    ) -> Option<Preemptible> {
        // The call's own request by its seed, and the lease it holds. A
        // request that the call did not place, or placed under no lease, is
        // listed nowhere: a listing ends at its lease's last word.
        let own = placed.as_ref().ok().and_then(Placement::listed_as);
        let left = consent.left(own.map(|(seed, ..)| seed));
        let wait = left.zip(own).and_then(|(offer, (_, lease, on))| {
            let rooms = self.in_force();
            let admitted = rooms.spec.engine().admitted()?;
            let stated = (offer.part, offer.pools, offer.band);
            let listed = admitted.list_placed(&offer.room, stated, &on, offer.carried)?;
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
        // A request its controller placed passed no step of this engine. The
        // host's link keeps its wait's mark by the lease; the placement is
        // asked for it after the call, so the placing reads none of this.
        #[cfg(feature = "follower")]
        let wait = wait.or_else(|| {
            let named = placed.as_ref().ok()?.waits_put_out()?;
            let held = Held::Named(named);
            Some(Preemptible { held })
        });
        wait
    }

    /// A decode its stages hear is counted at its answer, by the prompt it was issued for.
    pub(super) fn decode_listed(&self, answer: &DecideOutcome) {
        if let Some(issued) = answer.lease {
            if lease_events::stages_hear(&answer.decision, Side::Decode) {
                self.listings.counted(issued.lease.id.0, Side::Decode, || {
                    (issued.lease.prompt_size(), 0)
                });
            }
        }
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
    /// the file an earlier document. The call then asks again under the
    /// document in force, until an ask is taken: the asks end with the
    /// pushes, as those of a give-up do ([`Self::untaken`]). So no push
    /// turns a put-back into a refusal.
    ///
    /// Where no ticket is filed the wait ends with the refusal
    /// ([`PREEMPTED`]): the step is closed, or the admission holds as many
    /// tickets as a file counts.
    ///
    /// **The charge.** The filing says whether the request keeps its
    /// charge for its second run ([`Listed::asks`]): it is said behind the
    /// ticket, so a put-back that files none leaves the charge to the end
    /// of the run that was put out. Where a good end of that run trued the
    /// charge up first, the ticket says so
    /// ([`Tickets::trued`](super::tickets::Tickets::trued)): its turn takes
    /// no word of a charge, and the second run's end settles nothing.
    /// Where a good end that stated no count came first, the ticket keeps
    /// the part that was charged as cached, as a request's first ticket
    /// does: that end moved nothing. The ticket's number is known to
    /// nobody until this call ends, so no ask takes its turn up between
    /// the filing and that word.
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
            let mut answer = ask();
            while matches!(answer, Back::Earlier) {
                answer = ask();
            }
            match answer {
                Back::Filed {
                    id,
                    max_wait_micros,
                } => {
                    match listed.asks() {
                        None => self.tickets.trued(id),
                        Some(0) => {}
                        Some(cached) => self.tickets.charged_cached(id, cached),
                    }
                    Some((id, max_wait_micros))
                }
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
    /// lends the file an earlier document. The call then asks again under
    /// the document in force, until an ask is taken: an ask that stopped
    /// at a second push left the ticket on file, ahead of every waiting
    /// ticket of its queue, with nobody to take its turn.
    #[cold]
    #[inline(never)]
    fn untaken(&self, id: u64) {
        let now = Instant::now();
        until_taken(|| self.tickets.give_up_untaken(id, &*self.in_force(), now));
    }

    /// One word of the lease that `held` holds was told, under a spec that
    /// lists placed requests, or of a lease an earlier spec issued. A send
    /// updates its side's credit. Any other word ends the listing.
    /// A pair's guard lends no state of its sides, so the first end of either
    /// side ends the pair's listing, and from there nobody puts it out.
    ///
    /// Where an arrival put the request out, its room goes on here, after the
    /// telling ([`Self::ended`]). A given-up pair says its sides' ends one by
    /// one, and the side still standing holds part of the room, so a pair
    /// whose room no ticket took keeps its listing for its next word, which
    /// offers the room again.
    ///
    /// It answers whether the word ends the request's charge untrued, for the limits' part of
    /// the word ([`Self::told_listed`]). `settling` keeps the charges of a spec that states a
    /// limit of tokens: under any other, and for a lease of an earlier spec, no charge is read
    /// and the answer is `false`. A request put out ahead of its first byte is trued up once;
    /// its mark is read after the listing ends, so no arrival takes it from there. A single's
    /// last word is read for its charge out of line ([`ends_untrued`]). A pair's charge ends
    /// untrued whatever the word says: its guard lends no state of its sides. One load where
    /// the engine keeps no listing.
    pub(super) fn lease_said(
        &self,
        held: &HeldDecision<'_>,
        said: Said,
        settling: Option<&Admitted>,
    ) -> bool {
        let lease = held.lease.id.0;
        if let Said::Dispatched(dispatch, _) = said {
            let side = dispatch.side;
            if side != Side::Decode || !lease_events::stages_hear(held.decision, side) {
                self.listings.counted(lease, side, || {
                    lease_events::held_at_send(held, side, dispatch.target_index)
                });
            }
            return false;
        }
        let Some(mut listing) = self.listings.take(lease) else {
            return false;
        };
        let owes = self.ended(&listing, Some(held.target));
        let pair = held.lease.side != Side::Single;
        let listed = &listing.listed;
        let untrued = settling.is_some_and(|admitted| {
            listed.sent_none() && (pair || ends_untrued(admitted, held, said, listed))
        });
        if owes && pair {
            listing.owes = true;
            drop(self.listings.put(lease, listing));
        }
        untrued
    }

    /// The placement of a listed request, or of a pair's side, ended. One that could still be
    /// put out leaves the list; one an arrival put out hands its room once, whatever its host
    /// does with the wait, to its order of tickets in this call
    /// ([`Tickets::handed`](super::tickets::Tickets::handed)). Answers whether the room stands
    /// owed to the upkeep's pass; a listing that owes offers a room only if one is still owed.
    fn ended(&self, listing: &Listing, went: Option<&Target>) -> bool {
        let Some(list) = listing.room.put_out_list() else {
            return false;
        };
        let listed = &listing.listed;
        if listing.owes {
            // Pair's second side end: re-offer only if the owed turn still stands.
            return self.hand_evicted_room(&listing.room, listed, went, true);
        }
        if !list.ended(listed) {
            return false;
        }
        self.hand_evicted_room(&listing.room, listed, went, listed.live_guards() == 0)
    }

    /// Hands an evicted listing's room at most once across its placement end
    /// and any live `WorkerLoadGuard` drops.
    ///
    /// When `owe_if_unhanded` is `false` (another guard of this listing is
    /// still live), restates the worker and wakes a waiting ticket if the room
    /// already fits without recording an owed turn prematurely. When
    /// `owe_if_unhanded` is `true`, records at most one owed turn on `room`'s
    /// list if no ticket takes the room and `room` is still in force.
    fn hand_evicted_room(
        &self,
        room: &Arc<LoadLimits>,
        listed: &Listed,
        went: Option<&Target>,
        owe_if_unhanded: bool,
    ) -> bool {
        let Some(list) = room.put_out_list() else {
            return false;
        };
        let (rooms, now) = (self.in_force(), Instant::now());
        // Every guard drop and end restates the worker, whatever became of
        // the room's one turn: the worker's stated load includes the send
        // until it is restated, and a later drop may reopen another order, or
        // another admission sharing the worker, after the turn was handed. A
        // restate that reopens the worker for waiting tickets wakes them
        // behind the handoff, outside the handoff's lock.
        let reopened = match (went, rooms.spec.engine().admitted()) {
            (Some(went), Some(admitted)) => admitted.restated_of(went, &self.clock, now),
            _ => false,
        };
        let (owes, deferred) = {
            let mut state = listed.lock_handoff();
            'hand: {
                match *state {
                    Handoff::Done => break 'hand (false, None),
                    Handoff::Owed => {
                        // Upkeep or another path may already have consumed or
                        // forgiven the owed turn. Only re-offer if the owed turn
                        // still stands.
                        if !list.take_owed() {
                            *state = Handoff::Done;
                            break 'hand (false, None);
                        }
                    }
                    Handoff::Pending => {}
                }
                let order = (list.model(), listed.pools());
                let Some(current) = Rooms::room(&*rooms, room.name(), order.0, order.1) else {
                    *state = Handoff::Done;
                    break 'hand (false, None);
                };
                let same_room = current.number() == room.number();
                let (taken, deferred) = self.tickets.handed(&current, order, &*rooms, now);
                if taken {
                    *state = Handoff::Done;
                    break 'hand (false, deferred);
                }
                if !owe_if_unhanded || !same_room {
                    // Either another guard still holds part of the room, or a
                    // reload replaced `room` (do not record debt on the dead
                    // room's list, and allow any remaining guard drop to retry
                    // against the current room).
                    *state = Handoff::Pending;
                    break 'hand (false, deferred);
                }
                list.owe();
                *state = Handoff::Owed;
                (true, deferred)
            }
        };
        // Run any deferred eviction only after releasing `listed.lock_handoff()`
        // so a victim's synchronous waker dropping another guard of this batch
        // cannot deadlock on the same handoff mutex.
        self.tickets.seek_deferred(deferred, now);
        if reopened {
            self.tickets.reported(&*rooms, now);
        }
        owes
    }
}

/// What a guard the engine keeps on a worker's load tells it as the guard
/// goes. The guard knows this and not the engine.
pub(crate) trait LoadReleased: Sync {
    /// An unlisted guard of `(worker, rank)` dropped.
    fn in_flight_dropped(&'static self, worker: WorkerId, rank: u16);

    /// A listed `sent.in_flight` guard of `went` dropped, on `listed` of
    /// `room`. An evicted listing hands its room. Otherwise the worker is
    /// restated so `Restated` stays in sync with `Listed::live_guards` for
    /// subsequent preemption lookahead, and waiting tickets wake if this drop
    /// reopened the worker.
    fn listed_guard_dropped(&self, room: &Arc<LoadLimits>, listed: &Listed, went: &Target);

    /// The id of the engine's `sent.in_flight` wake, held off while a listed
    /// guard's load falls.
    fn in_flight_wake_id(&self) -> usize;
}

impl LoadReleased for InProcess {
    fn in_flight_dropped(&'static self, worker: WorkerId, rank: u16) {
        Self::in_flight_guard_dropped(self, worker, rank);
    }

    fn listed_guard_dropped(&self, room: &Arc<LoadLimits>, listed: &Listed, went: &Target) {
        if listed.was_put_out() {
            self.hand_evicted_room(room, listed, Some(went), listed.live_guards() == 0);
            return;
        }
        let (rooms, now) = (self.in_force(), Instant::now());
        if let Some(admitted) = rooms.spec.engine().admitted() {
            if admitted.restated_of(went, &self.clock, now) {
                self.tickets.reported(&*rooms, now);
            }
        }
    }

    fn in_flight_wake_id(&self) -> usize {
        Self::in_flight_wake_id(self)
    }
}

/// Drop-side release hook for an unlisted `WorkerLoadGuard` whose lifetime is
/// tracked independently of its placement's end (standalone `Placement::guard`
/// / `Placement::guard_ahead` guards, unpaired `Placed::ahead` guards, and
/// extra guards 2..N on an unlisted placement): rejudges the worker's live
/// `sent.in_flight` members and wakes owed tickets behind
/// `worker.decrement_load()`. Where the placement's end also runs, the second
/// rejudge is an idempotent no-op.
pub(crate) struct InFlightDrop {
    door: &'static dyn LoadReleased,
    worker: WorkerId,
    rank: u16,
}

impl InFlightDrop {
    pub(crate) fn new(door: &'static dyn LoadReleased, worker: WorkerId, rank: u16) -> Self {
        Self { door, worker, rank }
    }

    pub(crate) fn matches(&self, door: &dyn LoadReleased, worker: WorkerId, rank: u16) -> bool {
        ptr::addr_eq(self.door, door) && self.worker == worker && self.rank == rank
    }
}

impl GuardKept for InFlightDrop {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }
}

impl Drop for InFlightDrop {
    fn drop(&mut self) {
        self.door.in_flight_dropped(self.worker, self.rank);
    }
}

/// Handle kept on every `WorkerLoadGuard` of a listed preemptible single
/// request under `sent.in_flight` so `Listed::live_guards` decrements ahead of
/// `worker.decrement_load()` and dropping an evicted request restates the
/// worker and hands its room once to the current in-force room.
pub(crate) struct GuardHold {
    door: &'static dyn LoadReleased,
    room: Arc<LoadLimits>,
    listed: Arc<Listed>,
    target: Target,
    lease: u64,
    released: bool,
}

impl GuardHold {
    pub(super) fn new(
        door: &'static dyn LoadReleased,
        room: Arc<LoadLimits>,
        listed: Arc<Listed>,
        worker: WorkerId,
        dp_rank: u16,
        lease: u64,
    ) -> Self {
        Self {
            door,
            room,
            listed,
            target: Target {
                id: worker,
                dp_rank,
                ..Target::default()
            },
            lease,
            released: false,
        }
    }

    /// The lease id this guard hold tracks.
    pub(crate) const fn lease(&self) -> u64 {
        self.lease
    }

    /// Decrements `Listed::live_guards` immediately before `WorkerLoadGuard`
    /// decrements `worker.load()`, preserving `live_guards <= worker.load()`.
    pub(crate) fn before_release(&mut self) {
        if !self.released {
            self.released = true;
            self.listed.guard_removed();
        }
    }
}

impl GuardKept for GuardHold {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    fn before_release(&mut self) {
        Self::before_release(self);
    }

    fn release_with(&mut self, decrement: &mut dyn FnMut()) {
        self.before_release();
        // Suppress `WorkerRuntime`'s load-decrement observer for this engine
        // while `worker.decrement_load()` runs so `GuardHold::drop` executes
        // eviction handoff or restate cleanly without double-handing a slot.
        let _suppress = suppress_in_flight_decrement(self.door.in_flight_wake_id());
        decrement();
    }
}

impl Drop for GuardHold {
    fn drop(&mut self) {
        self.before_release();
        self.door
            .listed_guard_dropped(&self.room, &self.listed, &self.target);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/put_out/tests.rs"]
mod tests;
