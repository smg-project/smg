#[cfg(feature = "controller")]
use std::task::{Wake, Waker};
use std::{
    any::Any,
    cell::{Cell, RefCell},
    collections::hash_map::Entry,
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
use smg_worker::identity::basic::{GuardKept, Worker};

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
            booked,
            put_out::{Carried, GuardOwner, Handoff, List, Listed},
            suppress_in_flight_decrement, Admitted, LoadLimits, Part, DECODES, FIRST,
        },
        lease_events,
        view::WorkerId,
    },
    tracking::{
        lease::{Outcome, Said, Side, TransportClass},
        placement::Placement,
    },
};

thread_local! {
    static CONSENTS: Cell<bool> = const { Cell::new(false) };
    static OFFERED: RefCell<Vec<Offer>> = const { RefCell::new(Vec::new()) };
}

struct Offer {
    room: Arc<LoadLimits>,
    part: Part,
    pools: u8,
    band: i32,
    carried: Carried,
}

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

struct Consent {
    outer: bool,
    from: usize,
}

impl Consent {
    fn given() -> Self {
        Self {
            outer: CONSENTS.replace(true),
            from: OFFERED.with_borrow(Vec::len),
        }
    }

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
        // A call that unwound behind the step's word leaves offers: no later call of the thread
        // lists them.
        CONSENTS.set(self.outer);
        OFFERED.with_borrow_mut(|left| left.truncate(self.from));
    }
}

const SHARDS: usize = 16;

#[derive(Debug)]
struct Listing {
    room: Arc<LoadLimits>,
    listed: Arc<Listed>,
    sides: u8,
    decode_owed: bool,
    owes: bool,
}

#[derive(Debug, Default)]
pub(super) struct Listings {
    kept: AtomicUsize,
    shards: [Mutex<FxHashMap<u64, Listing>>; SHARDS],
}

impl Listings {
    /// The shard of `lease`: numbers count up, so leases that come together take different ones.
    fn of(&self, lease: u64) -> Option<&Mutex<FxHashMap<u64, Listing>>> {
        let at = usize::try_from(lease % SHARDS as u64).ok()?;
        self.shards.get(at)
    }

    fn keep(
        &self,
        lease: u64,
        room: &Arc<LoadLimits>,
        listed: &Arc<Listed>,
        decode_issued: bool,
    ) -> Option<Listing> {
        let listing = Listing {
            room: Arc::clone(room),
            listed: Arc::clone(listed),
            sides: listed.pools(),
            decode_owed: listed.pools() & DECODES != 0 && decode_issued,
            owes: false,
        };
        self.put(lease, listing)
    }

    fn put(&self, lease: u64, listing: Listing) -> Option<Listing> {
        let before = self.of(lease)?.lock().insert(lease, listing);
        if before.is_none() {
            self.kept.fetch_add(1, Ordering::Relaxed);
        }
        before
    }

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

    fn take_on_end(&self, lease: u64, end: (u8, Option<Side>)) -> Option<Listing> {
        if self.kept.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let mut shard = self.of(lease)?.lock();
        let Entry::Occupied(mut entry) = shard.entry(lease) else {
            return None;
        };
        let (ended_pools, keep_side) = end;
        let listing = entry.get_mut();
        listing.decode_owed &= ended_pools & DECODES == 0;
        listing.sides &= !ended_pools;
        if ended_pools & FIRST != 0 && !listing.decode_owed {
            listing.sides &= !DECODES;
        }
        if let Some(side) = keep_side {
            if listing.sides != 0
                && !listing.owes
                && !listing.listed.was_put_out()
                && listing.sides & listing.room.enforced_queue_pools() != 0
            {
                listing.room.sent_listed(&listing.listed, side, None);
                if !listing.listed.was_put_out() && listing.listed.stands() {
                    return None;
                }
            }
        }
        let taken = entry.remove();
        self.kept.fetch_sub(1, Ordering::Relaxed);
        Some(taken)
    }

    fn edit(&self, lease: u64, apply: impl FnOnce(&mut Listing)) {
        if self.kept.load(Ordering::Relaxed) != 0 {
            if let Some(shard) = self.of(lease) {
                if let Some(listing) = shard.lock().get_mut(&lease) {
                    apply(listing);
                }
            }
        }
    }

    /// Marks `lease`'s listing sent on `side`; call it ahead of recording the dispatch credit.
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

    pub(super) fn guard_added(
        &self,
        lease: u64,
        pool: usize,
        worker: &Arc<dyn Worker>,
    ) -> Option<(Arc<LoadLimits>, Arc<Listed>, GuardOwner)> {
        if self.kept.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let shard = self.of(lease)?;
        let shard = shard.lock();
        let listing = shard.get(&lease)?;
        if !listing.room.reads_in_flight_on(pool) {
            return None;
        }
        let owner = GuardOwner::of(worker);
        listing.listed.guard_added(pool, owner.clone());
        Some((
            Arc::clone(&listing.room),
            Arc::clone(&listing.listed),
            owner,
        ))
    }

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

    /// A given-up pair says its last word in the call that says its first, so a listing still
    /// waiting for a next word here waits for none.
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

    #[cfg(test)]
    pub(super) fn kept(&self) -> usize {
        self.kept.load(Ordering::Relaxed)
    }
}

#[cfg(feature = "controller")]
thread_local! {
    static UNFILED: Cell<Option<Offer>> = const { Cell::new(None) };
    static NAMED: Cell<Option<(GatewayId, u64)>> = const { Cell::new(None) };
}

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

#[cfg(feature = "controller")]
pub(crate) struct Consenting(Consent);

#[cfg(feature = "controller")]
impl Consenting {
    #[cold]
    #[inline(never)]
    pub(crate) fn begun() -> Self {
        Self(Consent::given())
    }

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

#[cfg(feature = "controller")]
pub(super) fn take_named() -> Option<(GatewayId, u64)> {
    NAMED.take()
}

fn completed_with_no_byte(outcome: &Outcome) -> bool {
    outcome.class == TransportClass::Cancelled && outcome.ttft_micros == 0
}

/// The contract has no word of its own for a put-out request; any other end is no put-out, whether
/// or not a byte went.
#[cfg(feature = "controller")]
pub(crate) fn sent_no_byte(said: &Said) -> bool {
    match said {
        Said::Released(_, reason) => matches!(reason, ReleaseReason::Abandoned),
        Said::Completed(outcome) => completed_with_no_byte(outcome),
        Said::Dispatched(..) => false,
    }
}

#[cfg(feature = "controller")]
impl Loaded<'_, '_> {
    /// Called after the word's telling, under a turn of the leases' files; takes the restates'
    /// lock, lets it go, then the tickets' lock, and no holder of either waits for a turn of the
    /// leases' files.
    #[cold]
    #[inline(never)]
    pub(crate) fn lease_said(
        self,
        (gateway, lease): (GatewayId, u64),
        said: &Said,
        went: impl FnOnce() -> Target,
        sent: impl FnOnce(Dispatch) -> (Side, Option<(u32, u32)>, bool),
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
                    let (side, held, _) = sent(*dispatch);
                    room.sent_listed(listed, side, held);
                };
                let listed = admitted.list_named(&room, (part, pools, band), &placed, waker, first);
                if let Some(listed) = listed {
                    admitted.keep_out(lease, OfLease::Listed { room, listed });
                }
            }
            (OfLease::Offered { .. }, _) => {}
            (OfLease::Listed { room, listed }, Said::Dispatched(dispatch, _)) => {
                let (side, counted, rebind) = sent(*dispatch);
                match (side, counted, rebind) {
                    (Side::Decode, Some((tokens, _)), true) => {
                        let placed = went();
                        listed.set_decode(Some(admitted), &room, &placed, tokens, None);
                    }
                    _ => room.sent_listed(&listed, side, counted),
                }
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
                // The request's own workers are restated first: their loads then read its
                // ended sends no more.
                let now = Instant::now();
                let (reopened, faults) = admitted.restated_of(&went(), &self.object.clock, now);
                self.object.note_upkeep(faults);
                let order = (list.model(), listed.pools());
                let (taken, deferred, wakes) = tickets.handed(&room, order, self.document, now);
                if !taken {
                    list.owe();
                }
                drop(wakes);
                tickets.seek_deferred(deferred, now);
                if reopened {
                    tickets.reported(self.document, now);
                }
            }
        }
    }
}

/// Until the host calls [`Self::first_byte`] or [`Self::commit`] the engine reads the request as
/// one that sent none.
#[must_use = "dropping the wait takes the request off the list of those an arrival may put out"]
pub struct Preemptible {
    held: Held,
}

const PREEMPTED: Unplaced = Unplaced::Shed {
    reason: ShedReason::Saturated,
    emptied_by: ADMISSION_PREEMPTED,
    retry_after_secs: 1,
    side: None,
};

enum Held {
    Listed {
        engine: &'static InProcess,
        room: Arc<LoadLimits>,
        listed: Arc<Listed>,
        lease: u64,
    },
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
    /// If eviction won, send no byte and read [`Self::preempted`]; under `always` keep watching for
    /// eviction after the byte, or call [`Self::commit`] to stop at the first byte.
    #[must_use]
    pub fn first_byte(&self) -> bool {
        self.may_send(List::first_byte)
    }

    /// `false`: eviction won, so send no byte; `true` rules out any later eviction, even under
    /// `always`.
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

    /// On [`Unplaced::Held`] the host must take the ticket's turn while it still keeps this wait
    /// (a wait dropped first gives the ticket up), then place the request again with it.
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

    #[cfg(test)]
    pub(crate) fn live_guards_on(&self, pool: usize) -> u32 {
        match &self.held {
            Held::Listed { listed, .. } => listed.live_guards_on(pool),
            #[cfg(feature = "follower")]
            Held::Named(_) => 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn peak_live_guards_on(&self, pool: usize) -> u32 {
        match &self.held {
            Held::Listed { listed, .. } => listed.peak_live_guards_on(pool),
            #[cfg(feature = "follower")]
            Held::Named(_) => 0,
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
                if let Some(id) = listed.backed() {
                    engine.untaken(id);
                }
                let Some(list) = room.put_out_list() else {
                    return;
                };
                if !list.let_go(listed) {
                    drop(engine.listings.take(*lease));
                }
            }
            #[cfg(feature = "follower")]
            Held::Named(mark) => {
                mark.ended();
            }
        }
    }
}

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

fn ended_side(pair: bool, said: Said) -> (u8, Option<Side>) {
    if !pair {
        return (FIRST, None);
    }
    match said {
        Said::Completed(out) if out.side == Side::Prefill => (FIRST, Some(Side::Prefill)),
        Said::Released(Some(Side::Prefill), _) => (FIRST, Some(Side::Prefill)),
        Said::Completed(out) if out.side == Side::Decode => {
            let keep = completed_with_no_byte(&out).then_some(Side::Decode);
            (DECODES, keep)
        }
        Said::Released(Some(Side::Decode), _) => (DECODES, Some(Side::Decode)),
        _ => (FIRST | DECODES, None),
    }
}

impl InProcess {
    /// `placing` must make its call on the thread that runs it; the wait is `None` for a request
    /// the call did not place, and a host that reads `None` owes no word of the first byte.
    #[inline]
    pub fn preemptible<'a>(
        &'static self,
        placing: impl FnOnce() -> Result<Placement<'a>, Unplaced>,
    ) -> (Result<Placement<'a>, Unplaced>, Option<Preemptible>) {
        if !self.can_preempt() {
            return (placing(), None);
        }
        let consent = Consent::given();
        let placed = placing();
        let wait = self.listed(consent, &placed);
        (placed, wait)
    }

    #[inline(never)]
    fn listed(
        &'static self,
        consent: Consent,
        placed: &Result<Placement<'_>, Unplaced>,
    ) -> Option<Preemptible> {
        let own = placed.as_ref().ok().and_then(Placement::listed_as);
        let left = consent.left(own.map(|(seed, ..)| seed));
        let chosen = placed.as_ref().ok().is_some_and(Placement::decode_chosen);
        let wait = left.zip(own).and_then(|(offer, (_, lease, on))| {
            let rooms = self.in_force();
            let admitted = rooms.spec.engine().admitted()?;
            let stated = (offer.part, offer.pools, offer.band);
            let owners = placed.as_ref().ok().map_or([None, None], |p| {
                [
                    offer
                        .room
                        .reads_in_flight_on(0)
                        .then(|| GuardOwner::of(&p.worker)),
                    offer
                        .room
                        .reads_in_flight_on(1)
                        .then(|| p.decode.as_ref().map(GuardOwner::of))
                        .flatten(),
                ]
            });
            let listed =
                admitted.list_placed_for(&offer.room, stated, &on, offer.carried, owners)?;
            // No lease's number is given twice: a listing that stood under this one is of a
            // lease that ended with no word.
            if let Some(before) = self.listings.keep(lease, &offer.room, &listed, !chosen) {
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
        #[cfg(feature = "follower")]
        let wait = wait.or_else(|| {
            let named = placed.as_ref().ok()?.waits_put_out()?;
            let held = Held::Named(named);
            Some(Preemptible { held })
        });
        wait
    }

    fn count_decode(&self, lease: u64, generation: u64, target: &Target, tokens: Option<u32>) {
        self.listings.edit(lease, |item| {
            item.decode_owed = true;
            let Some(tokens) = tokens else {
                item.listed.clear_decode_reserved();
                return;
            };
            let rooms = self.in_force_for(generation);
            let admitted = rooms.spec.engine().admitted().map(Arc::as_ref);
            item.listed
                .set_decode(admitted, &item.room, target, tokens, None);
        });
    }

    pub(super) fn decode_listed(
        &self,
        answer: &DecideOutcome,
        accepted: &Target,
        worker: &Arc<dyn Worker>,
        booked: Option<booked::Key>,
    ) {
        if let Some(issued) = answer.lease {
            if let Some(reserved) = answer.decision.pick().and_then(|pick| pick.targets.first()) {
                let tokens = lease_events::stages_hear(&answer.decision, Side::Decode)
                    .then(|| issued.lease.prompt_size());
                self.listings.edit(issued.lease.id.0, |item| {
                    item.decode_owed = true;
                    let owner = item
                        .room
                        .reads_in_flight_on(1)
                        .then(|| GuardOwner::of(worker));
                    let rooms = self.in_force_for(issued.lease.generation);
                    let admitted = rooms.spec.engine().admitted().map(Arc::as_ref);
                    item.listed.set_decode_issued(
                        admitted,
                        &item.room,
                        (reserved, accepted),
                        (tokens, owner, booked),
                    );
                });
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn put_back(&self, room: &LoadLimits, listed: &Listed) -> Unplaced {
        let filed = listed.back(|| {
            let model = room.put_out_list()?.model();
            let (band, pools) = (listed.band(), listed.pools());
            let ask = || {
                let (rooms, now) = (self.in_force(), Instant::now());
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

    /// A push between the document read and the file's lock lends an earlier one, so ask again:
    /// stopping would leave the ticket on file ahead of its queue with nobody to take its turn.
    #[cold]
    #[inline(never)]
    fn untaken(&self, id: u64) {
        let now = Instant::now();
        until_taken(|| self.tickets.give_up_untaken(id, &*self.in_force(), now));
    }

    pub(super) fn lease_said(
        &self,
        held: &HeldDecision<'_>,
        said: Said,
        settling: Option<&Admitted>,
    ) -> bool {
        let lease = held.lease.id.0;
        if let Said::Dispatched(dispatch, _) = said {
            let side = dispatch.side;
            if side == Side::Decode {
                // `decode_listed` counted `targets[0]` at issue; a send at a later index, or of a
                // decode no call issued, counts here.
                let at_issue = lease_events::stages_hear(held.decision, side)
                    && !held.decode.chosen
                    && dispatch.target_index == 0;
                let tokens = (!at_issue)
                    .then(|| lease_events::held_at_send(held, side, dispatch.target_index).0);
                self.count_decode(lease, held.lease.generation, held.target, tokens);
            } else {
                self.listings.counted(lease, side, || {
                    lease_events::held_at_send(held, side, dispatch.target_index)
                });
            }
            return false;
        }
        let pair = held.lease.side != Side::Single;
        let Some(mut listing) = self.listings.take_on_end(lease, ended_side(pair, said)) else {
            return false;
        };
        let owes = self.ended(&listing, Some(held.target));
        let listed = &listing.listed;
        let untrued = settling.is_some_and(|admitted| {
            listed.sent_none() && (pair || ends_untrued(admitted, held, said, listed))
        });
        if owes && listing.sides & listing.room.enforced_queue_pools() != 0 {
            listing.owes = true;
            drop(self.listings.put(lease, listing));
        }
        untrued
    }

    /// Answers whether the room stands owed to the upkeep's pass.
    fn ended(&self, listing: &Listing, went: Option<&Target>) -> bool {
        let Some(list) = listing.room.put_out_list() else {
            return false;
        };
        let listed = &listing.listed;
        if listing.owes {
            return self.hand_evicted_room(&listing.room, listed, went, true);
        }
        if !list.ended(listed) {
            return false;
        }
        self.hand_evicted_room(&listing.room, listed, went, listed.total_live_guards() == 0)
    }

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
        // Every guard drop and end restates the worker, whatever became of the room's one turn: its
        // stated load includes the send until restated.
        let (reopened, faults) = match (went, rooms.spec.engine().admitted()) {
            (Some(went), Some(admitted)) => admitted.restated_of(went, &self.clock, now),
            _ => (false, 0),
        };
        self.note_upkeep(faults);
        let mut wakes = None;
        let (owes, deferred) = {
            let mut state = listed.lock_handoff();
            'hand: {
                match *state {
                    Handoff::Done => break 'hand (false, None),
                    Handoff::Owed => {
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
                let (taken, deferred, pending) = self.tickets.handed(&current, order, &*rooms, now);
                wakes = Some(pending);
                if taken {
                    *state = Handoff::Done;
                    break 'hand (false, deferred);
                }
                if !owe_if_unhanded || !same_room {
                    // Another guard still holds part of the room, or a reload replaced `room`:
                    // record no debt on a dead room's list; a remaining guard drop retries against
                    // the current room.
                    *state = Handoff::Pending;
                    break 'hand (false, deferred);
                }
                list.owe();
                *state = Handoff::Owed;
                (true, deferred)
            }
        };
        if let Some(wakes) = wakes {
            self.word_caught(|| drop(wakes));
        }
        // Run deferred eviction only after releasing `listed.lock_handoff()` so a victim's
        // synchronous waker dropping another guard cannot deadlock on it.
        if deferred.is_some() {
            self.word_caught(|| self.tickets.seek_deferred(deferred, now));
        }
        if reopened {
            self.word_caught(|| self.tickets.reported(&*rooms, now));
        }
        owes
    }
}

pub(crate) trait LoadReleased: Sync {
    fn in_flight_dropped(&'static self, worker: WorkerId, rank: u16);

    fn in_flight_replica(&'static self, worker: WorkerId, rank: u16);

    fn listed_guard_dropped(&self, room: &Arc<LoadLimits>, listed: &Listed, went: &Target);

    fn in_flight_wake_id(&self) -> usize;
}

impl LoadReleased for InProcess {
    fn in_flight_dropped(&'static self, worker: WorkerId, rank: u16) {
        Self::in_flight_guard_dropped(self, worker, rank);
    }

    fn in_flight_replica(&'static self, worker: WorkerId, rank: u16) {
        let _ = Self::replica_guard_added(self, worker, rank, None, FIRST, None);
    }

    fn listed_guard_dropped(&self, room: &Arc<LoadLimits>, listed: &Listed, went: &Target) {
        if listed.was_put_out() {
            self.hand_evicted_room(room, listed, Some(went), listed.total_live_guards() == 0);
            return;
        }
        let (rooms, now) = (self.in_force(), Instant::now());
        if let Some(admitted) = rooms.spec.engine().admitted() {
            let (reopened, faults) = admitted.restated_of(went, &self.clock, now);
            self.note_upkeep(faults);
            if reopened {
                self.word_caught(|| self.tickets.reported(&*rooms, now));
            }
        }
    }

    fn in_flight_wake_id(&self) -> usize {
        Self::in_flight_wake_id(self)
    }
}

/// Where the placement's end also runs, the second rejudge is an idempotent no-op.
#[derive(Clone)]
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

    pub(crate) fn replicate(&self) -> Self {
        self.door.in_flight_replica(self.worker, self.rank);
        self.clone()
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

pub(crate) struct GuardHold {
    door: &'static dyn LoadReleased,
    room: Arc<LoadLimits>,
    listed: Arc<Listed>,
    target: Target,
    lease: u64,
    pool: usize,
    owner: GuardOwner,
    released: bool,
}

impl GuardHold {
    pub(super) fn new(
        door: &'static dyn LoadReleased,
        room: Arc<LoadLimits>,
        listed: Arc<Listed>,
        (worker, dp_rank): (WorkerId, u16),
        (lease, pool): (u64, usize),
        owner: GuardOwner,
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
            pool,
            owner,
            released: false,
        }
    }

    pub(crate) const fn lease(&self) -> u64 {
        self.lease
    }

    pub(crate) const fn pool(&self) -> usize {
        self.pool
    }

    pub(crate) fn matches_target(
        &self,
        door: &'static InProcess,
        worker: WorkerId,
        dp_rank: u16,
        lease: u64,
        pool: usize,
    ) -> bool {
        !self.released
            && ptr::addr_eq(self.door, door)
            && self.target.id == worker
            && self.target.dp_rank == dp_rank
            && self.lease == lease
            && self.pool == pool
    }

    /// Decrements `Listed::live_guards` immediately before `WorkerLoadGuard`
    /// decrements `worker.load()`, preserving `live_guards <= worker.load()`.
    pub(crate) fn before_release(&mut self) {
        if !self.released {
            self.released = true;
            self.listed.guard_removed(self.pool, &self.owner);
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
        // Suppress `WorkerRuntime`'s load-decrement observer while `worker.decrement_load()` runs,
        // so `GuardHold::drop` does the handoff or restate without handing a slot twice.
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
