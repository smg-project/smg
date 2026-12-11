//! A host's side of a request that an arrival may put out (`can_preempt`):
//! the placing call that takes the wait ([`InProcess::preemptible`]), the
//! wait ([`Preemptible`]), and what the engine keeps of a listed request
//! until its placement ends ([`Listings`]).
//!
//! An admission whose queues state the right keeps a list of the requests
//! it placed ([`List`](crate::engine::framework::admission::put_out::List)).
//! A request is listed only where its host takes the wait: a host that never
//! does has no request put out. The admission step hands nothing back beside
//! its answer, so the calling thread carries the consent across the placing
//! call: the step leaves each request it passed under its own seed
//! ([`offer`]), and the entry lists only the request whose seed is the
//! call's. A request a stage places inside the call is another call's.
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
use super::{unplaced::Unplaced, InProcess};
#[cfg(feature = "follower")]
use crate::engine::framework::admission::put_out::Mark;
#[cfg(feature = "controller")]
use crate::{
    engine::framework::admission::put_out::OfLease,
    store::GatewayId,
    tracking::lease::{Dispatch, ReleaseReason, TransportClass},
};
use crate::{
    engine::{
        decision::{ShedReason, Target, ADMISSION_PREEMPTED},
        decision_engine::HeldDecision,
        framework::admission::{put_out::Listed, LoadLimits, Part},
        lease_events,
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
/// the calling thread runs its placing call through: its `part` stands
/// booked on `pools`, and `seed` is its placing call's seed. Nothing is left
/// where the thread runs no such call, the load limits keep no list, or no
/// entry with the right lies over `band`. A request that a stage places from
/// inside the call leaves its own offer; the entry tells them apart by seed.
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

    /// The listing of the lease that `held` holds, where one stands, was
    /// sent on `side` to the target at `index`: a count took the send
    /// ([`LoadLimits::sent_listed`]).
    fn sent(&self, held: &HeldDecision<'_>, side: Side, index: u8) {
        if self.kept.load(Ordering::Relaxed) == 0 {
            return;
        }
        let Some(shard) = self.of(held.lease.id.0) else {
            return;
        };
        if let Some(listing) = shard.lock().get(&held.lease.id.0) {
            let holds = lease_events::held_at_send(held, side, index);
            listing.room.sent_listed(&listing.listed, side, Some(holds));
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
    /// A word of the lease `lease`, which `gateway` holds, under a spec whose admissions
    /// may put a placed request out ([`OfLease`]). A send lists the lease as the newest of
    /// its band (an arrival puts out the request whose send it heard last); each send moves
    /// the listing to what the counts hold of its side, which `sent` reads off the file
    /// ([`LoadLimits::sent_listed`]). An end or release of a lease no arrival named leaves the
    /// list. A named one counts as put out, by its band and the arrival's, where
    /// [`sent_no_byte`] holds, and otherwise as a lost try, even where its gateway put the
    /// request out just as its worker's answer ended. A put-out lease's room goes to its
    /// order of tickets in this call, after the workers `went` states are restated (`went`
    /// is called for no other lease); a room no ticket takes is owed to the upkeep's next
    /// pass. A lease of an earlier spec keeps nothing here; one a new leader learned from a
    /// gateway's hello was offered to no list.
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
        sent: impl FnOnce(Dispatch) -> (Side, Option<u32>),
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
                Said::Dispatched(dispatch, _),
            ) => {
                let waker = Waker::from(Arc::new(Names { gateway, lease }));
                let list = room.put_out_list();
                let listed = list.and_then(|list| list.list_named(part, pools, band, waker));
                if let Some(listed) = listed {
                    let (side, held) = sent(*dispatch);
                    room.sent_listed(&listed, side, held);
                    admitted.keep_out(lease, OfLease::Listed { room, listed });
                }
            }
            // An end ahead of the send: the request stood on no list.
            (OfLease::Offered { .. }, _) => {}
            (OfLease::Listed { room, listed }, Said::Dispatched(dispatch, _)) => {
                let (side, held) = sent(*dispatch);
                room.sent_listed(&listed, side, held);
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

    /// A decode call issued the decode of the lease `lease`, and the counts took it with no word
    /// of the lease: its listing holds the decodes as behind a counted send.
    #[cold]
    #[inline(never)]
    pub(crate) fn decode_call_issued(self, lease: u64) {
        let admitted = self.document.spec.engine().admitted();
        let Some(admitted) = admitted.filter(|on| on.puts_out()) else {
            return;
        };
        let Some(kept) = admitted.take_out(lease) else {
            return;
        };
        if let OfLease::Listed { room, listed } = &kept {
            room.sent_listed(listed, Side::Decode, Some(0));
        }
        admitted.keep_out(lease, kept);
    }
}

/// A placed request that an arrival may put out, as its host holds it. Until
/// the host tells the first byte ([`Self::first_byte`]) the engine reads the
/// request as one that sent none; the host waits for the put-out with
/// [`Self::preempted`]. The request leaves the list where its placement ends
/// or the value drops; a put-out one's placement end hands its room to the
/// waiting tickets in that call, whenever the value drops. A request its
/// controller placed stands on no list of this engine, and dropping its value
/// hands nothing on here: its controller hands the room on at the lease's end.
#[must_use = "dropping the wait takes the request off the list of those an arrival may put out"]
pub struct Preemptible {
    held: Held,
}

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
    /// The first byte of the request's answer is about to go: `true` where it
    /// may, and from then on no arrival puts the request out; `false` where an
    /// arrival put it out first, so its host sends no byte and answers by what
    /// [`Self::preempted`] ends with. One compare-and-swap against the engine's
    /// own decides, so exactly one wins; asking again, or after the placement
    /// ends, reads the same answer. For a request its controller placed, the
    /// other side is that controller's frame that names the request's lease.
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

    /// Ends where an arrival puts the request out, with the refusal its host
    /// answers by: [`Refusal::Preempted`](super::unplaced::Refusal::Preempted)
    /// with a retry hint of one second. The host then ends its call to the
    /// worker, as for any request it gives up, and ends the placement. It never
    /// ends for a request whose first byte went or whose placement ended: its
    /// host selects it beside the request's own work.
    pub async fn preempted(&self) -> Unplaced {
        let put_out = poll_fn(|cx| match &self.held {
            Held::Listed { listed, .. } => listed.poll_put_out(cx),
            #[cfg(feature = "follower")]
            Held::Named(mark) => mark.poll_put_out(cx),
        });
        put_out.await;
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
        match &self.held {
            Held::Listed {
                engine,
                room,
                listed,
                lease,
            } => {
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

impl InProcess {
    /// Runs `placing`, one placing call of this engine on the calling thread, for a host that takes
    /// the wait for its request being put out: the call's answer, and that wait where the engine
    /// listed the request. Calling through here is the host's consent: a request placed by any
    /// other call is never put out. `placing` must make its call on the thread that runs it. The
    /// wait is `None` for a request the call did not place, and where no admission in force holds
    /// its band, no entry with the right lies over its band, or no part of it stands booked; a host
    /// that reads `None` owes no word of the first byte. A request its controller's answer placed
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

    /// One word of the lease that `held` holds was told, under a spec that
    /// lists placed requests, or of a lease an earlier spec issued. A send
    /// ends nothing: a single's or a prefill's send moves the listing to the
    /// tokens left to prefill that it counts ([`LoadLimits::sent_listed`]).
    /// Any other word ends the listing of the lease's request.
    /// A pair's guard lends no state of its sides, so the first end of either
    /// side ends the pair's listing, and from there nobody puts it out.
    ///
    /// Where an arrival put the request out, its room goes on here, after the
    /// telling ([`Self::ended`]). A given-up pair says its sides' ends one by
    /// one, and the side still standing holds part of the room, so a pair
    /// whose room no ticket took keeps its listing for its next word, which
    /// offers the room again. One load where the engine keeps no listing.
    pub(super) fn lease_said(&self, held: &HeldDecision<'_>, said: Said) {
        if let Said::Dispatched(dispatch, _) = said {
            // A guard says its lease's own side. A pair's decode keeps its
            // pool: its issue or this send is counted.
            if dispatch.side != Side::Decode {
                self.listings
                    .sent(held, dispatch.side, dispatch.target_index);
            }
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
        // A sent request stands in its workers' parts until they are restated:
        // restate `went` first. Nothing is booked in another part's place: the
        // one booking is tried against every sum.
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
